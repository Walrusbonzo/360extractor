//! The editor window: playback, clip/keyframe editing and exports.

mod audio;
mod clip_panel;
mod export_dialog;
mod export_panel;
mod timeline;
mod viewer;

#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use egui::{Key, KeyboardShortcut, Modifiers, RichText};
use ext360_core::gyro::{MotionTrack, StabMode, StabSettings, Stabilizer};
use ext360_core::insv::{probe, InsvInfo};
use ext360_core::project::{view_from_matrix, wrap180, Clip, Easing, Keyframe, Project, View};
use ext360_core::Projection;
use ext360_media::{self as media, HwAccel};

use crate::decode::{Decode, Decoded, Reader};

/// Non-blocking read from a frame reader.
enum Poll {
    Empty,
    Eof,
    Frame(Decoded),
}

fn poll(r: &Reader) -> Poll {
    match r.get(Some(Duration::ZERO)) {
        Ok(Some(f)) => Poll::Frame(f),
        Ok(None) => Poll::Eof,
        Err(_) => Poll::Empty,
    }
}

use ext360_core::mat::{mul, transpose};
use crate::render;
use crate::settings::Settings;
use audio::AudioPlayer;
use clip_panel::ClipPanel;
pub use export_dialog::VideoExportSettings;
use export_dialog::{ExportVideoDialog, VideoMode};
use export_panel::ExportPanel;
use timeline::{fmt_time, Timeline};
pub use export_panel::Scope as ExportScope;
use viewer::Viewer;

const PREVIEW_SIZES: [(u32, &str); 5] = [
    (1024, "Low (1024 px per lens)"),
    (1536, "Medium (1536 px)"),
    (1920, "High (1920 px)"),
    (2880, "Very high (2880 px)"),
    (0, "Full resolution"),
];

const HELP: &str = "VIEWER
Drag: look around · Wheel: zoom · Shift+drag or right-drag: roll · Double-click: centre on that point
Tab: 360° overview (click to aim) · R: reset view · L: roll 0 · = / −: zoom
Horizon lock (side panel): keeps the horizon level using the camera's motion sensors, so dragging never tilts it
Stabilisation and rolling shutter correction: also in the side panel (X5 footage)
H: without horizon lock, set level from the current view (for a fixed, tilted mount)

PLAYBACK
Space: play/pause · ←/→: frame · Shift+←/→: 1 s · Ctrl+←/→: 10 s · Home/End

EDITING
I / O: mark in/out · C: add clip from marks · Shift+Del: delete clip
K: set keyframe from the current view · Del: delete keyframe · [ / ]: previous/next keyframe · Esc: discard view change

TIMELINE
Click/drag: scrub · Drag clip edges: trim · Drag diamonds: move keyframes · Wheel: scroll · Ctrl+wheel: zoom · Double-click ruler: fit";

/// What to do once the "unsaved changes" question has been answered.
#[derive(Clone)]
enum After {
    OpenVideo(PathBuf),
    OpenProject(PathBuf),
    OpenVideoDialog,
    OpenProjectDialog,
    Quit,
}

#[derive(Clone)]
enum Confirm {
    DeleteClip(String),
    OverwriteClips,
    OverwriteVideo,
    StopExport,
    SetLevel,
}

/// Work to run on the app after a dialog closes.
type Deferred = Box<dyn FnOnce(&mut App)>;
/// A menu entry: label, shortcut text, action.
type MenuItem = (&'static str, &'static str, fn(&mut App));

enum Dialog {
    Message { title: String, text: String, error: bool },
    Unsaved(After),
    Confirm { title: String, text: String, what: Confirm },
    ExportVideo(Box<ExportVideoDialog>),
}

struct Progress {
    title: String,
    done: u64,
    total: u64,
    msg: String,
}

enum ExportOutcome {
    Done(Vec<PathBuf>, Option<String>),
    Cancelled,
    Failed(String),
}

struct ExportTask {
    progress: Arc<Mutex<Progress>>,
    cancel: Arc<AtomicBool>,
    result: mpsc::Receiver<ExportOutcome>,
}

/// A fully specified export waiting for the overwrite question.
enum PendingExport {
    Clips { jobs: Vec<render::ClipJob>, join: Option<PathBuf> },
    Video { mode: VideoMode, out: PathBuf, job: Option<Box<render::ClipJob>> },
}

pub struct App {
    settings: Settings,
    info: Option<Arc<InsvInfo>>,
    decode: Decode,
    project: Project,
    /// The open file's motion data, or why there is none.
    motion: Result<MotionTrack, String>,
    /// Smoothness slider position while it is being dragged.
    smoothness_drag: Option<f64>,
    dirty: bool,
    index: u64,
    playing: bool,
    reader: Option<Reader>,
    next_frame: Option<Decoded>,
    play_t0: Option<Instant>,
    play_idx0: u64,
    seek_reader: Option<Reader>,
    seek_accurate: bool,
    pending_seek: Option<(u64, bool)>,
    selected_id: Option<String>,
    selected_key: Option<usize>,
    override_view: Option<View>,
    free_view: View,
    mark_in: Option<f64>,
    mark_out: Option<f64>,
    loop_clip: bool,
    audio: AudioPlayer,
    viewer: Viewer,
    timeline: Timeline,
    panel: ClipPanel,
    export_panel: ExportPanel,
    status: Option<(String, Instant, Duration)>,
    dialog: Option<Dialog>,
    export: Option<ExportTask>,
    pending_export: Option<PendingExport>,
    allow_close: bool,
}

impl App {
    pub fn new(cc: &eframe::CreationContext, open: Option<PathBuf>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        let settings = Settings::load();
        let mut audio = AudioPlayer::default();
        audio.set_muted(settings.muted);
        let mut app = App {
            settings,
            info: None,
            decode: Decode::Pipe(HwAccel::None),
            project: Project::default(),
            motion: Err(String::new()),
            smoothness_drag: None,
            dirty: false,
            index: 0,
            playing: false,
            reader: None,
            next_frame: None,
            play_t0: None,
            play_idx0: 0,
            seek_reader: None,
            seek_accurate: true,
            pending_seek: None,
            selected_id: None,
            selected_key: None,
            override_view: None,
            free_view: View::default(),
            mark_in: None,
            mark_out: None,
            loop_clip: false,
            audio,
            viewer: Viewer::default(),
            timeline: Timeline::default(),
            panel: ClipPanel::default(),
            export_panel: ExportPanel::new(&Settings::default(), &Project::default(), HwAccel::None),
            status: None,
            dialog: None,
            export: None,
            pending_export: None,
            allow_close: false,
        };
        if let Some(p) = open {
            app.open_path(p);
        }
        app
    }

    // ================================================================== messages
    fn status(&mut self, msg: impl Into<String>, secs: u64) {
        self.status = Some((msg.into(), Instant::now(), Duration::from_secs(secs)));
    }

    fn error(&mut self, title: &str, text: impl Into<String>) {
        self.dialog = Some(Dialog::Message { title: title.into(), text: text.into(), error: true });
    }

    fn info_box(&mut self, title: &str, text: impl Into<String>) {
        self.dialog = Some(Dialog::Message { title: title.into(), text: text.into(), error: false });
    }

    // ================================================================== files
    /// None = automatic choice.
    fn hw_pref(&self) -> Option<HwAccel> {
        HwAccel::from_name(&self.settings.hwaccel)
    }

    fn start_dir(&self) -> PathBuf {
        self.settings
            .last_dir
            .clone()
            .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from("/"))
    }

    fn open_path(&mut self, p: PathBuf) {
        let ext = p.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        if ext == "e360" {
            self.request(After::OpenProject(p));
        } else {
            self.request(After::OpenVideo(p));
        }
    }

    /// Run an action, asking about unsaved changes first if needed.
    fn request(&mut self, after: After) {
        if self.dirty && !matches!(after, After::Quit if self.allow_close) {
            self.dialog = Some(Dialog::Unsaved(after));
        } else {
            self.run_after(after);
        }
    }

    fn run_after(&mut self, after: After) {
        match after {
            After::OpenVideo(p) => {
                self.open_video(&p, None);
            }
            After::OpenProject(p) => self.open_project(&p),
            After::OpenVideoDialog => {
                if let Some(p) = rfd::FileDialog::new()
                    .set_title("Open Insta360 video or photo")
                    .set_directory(self.start_dir())
                    .add_filter("Insta360 video or photo", &["insv", "INSV", "insp", "INSP", "mp4", "MP4"])
                    .add_filter("All files", &["*"])
                    .pick_file()
                {
                    self.open_video(&p, None);
                }
            }
            After::OpenProjectDialog => {
                if let Some(p) = rfd::FileDialog::new()
                    .set_title("Open project")
                    .set_directory(self.start_dir())
                    .add_filter("360 Extractor project", &["e360"])
                    .pick_file()
                {
                    self.open_project(&p);
                }
            }
            After::Quit => {
                self.allow_close = true;
                self.dirty = false;
            }
        }
    }

    fn open_video(&mut self, path: &Path, project: Option<Project>) -> bool {
        let probed = probe(path).and_then(|mut i| {
            if let Some(p) = &project {
                p.apply_photo_timing(&mut i)?;
            }
            Ok(i)
        });
        let info = match probed {
            Ok(i) => Arc::new(i),
            Err(e) => {
                self.error("Could not open file", format!("{}\n\n{e:#}", path.display()));
                return false;
            }
        };
        let (decode, decode_note) = Decode::choose(&info, self.hw_pref());
        self.stop_playback();
        self.close_seek(false);
        let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        self.motion = MotionTrack::load(&info).map_err(|e| format!("{e:#}"));
        let new = project.is_none();
        let mut proj = project.unwrap_or_default();
        if new && self.motion.is_ok() {
            proj.stab = self.settings.stab;
        }
        // The export panel always starts from its last choices.
        // Until a folder has been chosen, keep the project's.
        let mut export = self.settings.export.clone();
        if export.out_dir.is_empty() {
            export.out_dir = std::mem::take(&mut proj.export.out_dir);
        }
        proj.export = export;
        proj.source = abs.to_string_lossy().into_owned();
        self.project = proj;
        self.settings.last_dir = path.parent().map(Path::to_path_buf);
        self.settings.save();
        self.dirty = false;
        self.selected_id = None;
        self.selected_key = None;
        self.override_view = None;
        self.free_view = View::default();
        self.mark_in = None;
        self.mark_out = None;
        self.index = 0;
        if let Some(err) = self.viewer.set_source(&info) {
            self.error("Rendering problem", err);
        }
        self.update_stab();
        self.viewer.aspect = self.project.export.width as f64 / self.project.export.height.max(1) as f64;
        self.timeline.set_source(info.duration, info.fps.as_f64());
        let no_cal = info.calibration.is_empty();
        self.info = Some(info);
        self.decode = decode;
        self.sync_export_panel();
        if let Some(n) = decode_note {
            eprintln!("ext360: {n}");
        }
        if no_cal {
            self.status("No Insta360 calibration found; using a generic fisheye model.", 8);
        }
        self.check_decoder_pref();
        if let (Err(e), false) = (&self.motion, self.project.stab.is_off()) {
            let text = format!("This project uses stabilisation, but {e}. Its views will not point where they did.");
            self.error("Stabilisation unavailable", text);
        }
        self.seek_index(0, true);
        true
    }

    fn open_project(&mut self, path: &Path) {
        let proj = match Project::load(path) {
            Ok(p) => p,
            Err(e) => return self.error("Could not open project", format!("{e:#}")),
        };
        let mut src = PathBuf::from(&proj.source);
        if !src.exists() {
            let alt = path.parent().unwrap_or(Path::new(".")).join(src.file_name().unwrap_or_default());
            if alt.exists() {
                src = alt;
            } else {
                match rfd::FileDialog::new()
                    .set_title(format!("Locate source file ({})", src.display()))
                    .set_directory(path.parent().unwrap_or(Path::new("/")))
                    .add_filter("Insta360 video or photo", &["insv", "insp", "mp4"])
                    .pick_file()
                {
                    Some(p) => src = p,
                    None => return,
                }
            }
        }
        self.dirty = false;
        if self.open_video(&src, Some(proj)) {
            self.project.path = Some(path.to_path_buf());
            if let Some(id) = self.project.clips.first().map(|c| c.id.clone()) {
                self.select_clip(Some(id));
            }
        }
    }

    fn save_project(&mut self, ask: bool) -> bool {
        if self.info.is_none() {
            return false;
        }
        let mut path = self.project.path.clone();
        if ask || path.is_none() {
            let default = path.clone().unwrap_or_else(|| PathBuf::from(&self.project.source).with_extension("e360"));
            let Some(mut p) = rfd::FileDialog::new()
                .set_title("Save project")
                .set_directory(default.parent().unwrap_or(Path::new("/")))
                .set_file_name(default.file_name().unwrap_or_default().to_string_lossy())
                .add_filter("360 Extractor project", &["e360"])
                .save_file()
            else {
                return false;
            };
            if !matches!(p.extension().and_then(|e| e.to_str()), Some("e360")) {
                p.as_mut_os_string().push(".e360");
            }
            path = Some(p);
        }
        let path = path.unwrap();
        if let Err(e) = self.project.save(&path) {
            self.error("Could not save project", format!("{e:#}"));
            return false;
        }
        self.dirty = false;
        self.status(format!("Saved {}", path.display()), 4);
        true
    }

    fn title(&self) -> String {
        if self.info.is_none() {
            return "360 Extractor".into();
        }
        let p = self.project.path.clone().unwrap_or_else(|| PathBuf::from(&self.project.source));
        let name = p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        format!("{name}{} — 360 Extractor", if self.dirty { " •" } else { "" })
    }

    fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    // ================================================================== playback
    fn lens_px(&self) -> u32 {
        let Some(info) = &self.info else { return 1024 };
        let full = info.lens_size;
        let px = if self.settings.preview_px == 0 { full } else { full.min(self.settings.preview_px) };
        px - px % 4
    }

    fn check_decoder_pref(&mut self) {
        if self.decode == Decode::Photo {
            return; // always decoded on the CPU, once
        }
        if let Some(pref) = self.hw_pref().filter(|p| *p != self.decode.pipe_hw()) {
            self.status(format!("{} isn't available for this file here; using {}.", pref.label(), self.decode.label()), 10);
        }
    }

    fn set_hwaccel(&mut self, name: &str) {
        self.settings.hwaccel = name.to_string();
        let pref = self.hw_pref();
        self.settings.save();
        let Some(info) = self.info.clone() else { return };
        let was = self.playing;
        self.stop_playback();
        self.close_seek(false);
        self.decode = Decode::choose(&info, pref).0;
        self.check_decoder_pref();
        self.seek_index(self.index, true);
        if was {
            self.play();
        }
    }

    fn set_preview(&mut self, px: u32) {
        self.settings.preview_px = px;
        self.settings.save();
        if self.info.is_some() {
            let was = self.playing;
            self.stop_playback();
            self.seek_index(self.index, true);
            if was {
                self.play();
            }
        }
    }

    fn time(&self) -> f64 {
        self.info.as_ref().map_or(0.0, |i| i.frame_to_time(self.index))
    }

    fn toggle_play(&mut self) {
        if self.playing {
            self.stop_playback();
            self.seek_index(self.index, true); // make sure the exact frame is on screen
        } else {
            self.play();
        }
    }

    fn play(&mut self) {
        let Some(info) = self.info.clone() else { return };
        if self.export.is_some() {
            return;
        }
        if self.index + 1 >= info.nb_frames {
            self.index = 0;
        }
        self.close_seek(false);
        self.override_view = None;
        self.playing = true;
        match Reader::open(&info, self.index, self.lens_px(), self.decode, None, 4, true) {
            Ok(r) => self.reader = Some(r),
            Err(e) => {
                self.playing = false;
                self.error("Could not start the decoder", e.to_string());
            }
        }
        self.next_frame = None;
        self.play_t0 = None;
        self.play_idx0 = self.index;
    }

    fn stop_playback(&mut self) {
        self.audio.stop();
        if let Some(mut r) = self.reader.take() {
            r.close();
        }
        self.next_frame = None;
        self.playing = false;
    }

    fn tick(&mut self) {
        let Some(info) = self.info.clone() else { return };
        let Some(reader) = &self.reader else { return };
        if self.play_t0.is_none() {
            match poll(reader) {
                Poll::Empty => {}
                Poll::Eof => self.playback_ended(),
                Poll::Frame(f) => {
                    self.play_t0 = Some(Instant::now());
                    self.play_idx0 = f.index();
                    if info.has_audio {
                        self.audio.start(&info.path, info.frame_to_time(f.index()));
                    }
                    self.display(f);
                }
            }
            return;
        }
        let target = self.play_idx0 + (self.play_t0.unwrap().elapsed().as_secs_f64() * info.fps.as_f64()) as u64;
        let mut show = None;
        loop {
            let f = match self.next_frame.take() {
                Some(f) => Poll::Frame(f),
                None => poll(self.reader.as_ref().unwrap()),
            };
            match f {
                Poll::Empty => break,
                Poll::Eof => {
                    if show.is_none() {
                        self.playback_ended();
                        return;
                    }
                    break;
                }
                Poll::Frame(f) => {
                    if f.index() > target {
                        self.next_frame = Some(f);
                        break;
                    }
                    let at_target = f.index() == target;
                    show = Some(f);
                    if at_target {
                        break;
                    }
                }
            }
        }
        if let Some(f) = show {
            self.display(f);
            let started = info.frame_to_time(self.play_idx0);
            let clip = self.selected_id.as_deref().and_then(|id| self.project.clip_by_id(id)).cloned();
            if let Some(clip) = clip {
                if self.loop_clip && clip.start - 1e-6 <= started && started < clip.end && self.time() >= clip.end {
                    self.stop_playback();
                    self.index = info.time_to_frame(clip.start);
                    self.play();
                }
            }
        }
    }

    fn playback_ended(&mut self) {
        self.stop_playback();
        self.seek_index(self.index, true);
    }

    fn display(&mut self, f: Decoded) {
        self.index = f.index();
        self.viewer.show_frame(f);
    }

    fn step(&mut self, n: i64) {
        if self.info.is_some() {
            if self.playing {
                self.stop_playback();
            }
            self.seek_index((self.index as i64 + n).max(0) as u64, true);
        }
    }

    fn step_seconds(&mut self, s: f64) {
        if let Some(info) = &self.info {
            let n = (s * info.fps.as_f64()).round() as i64;
            self.step(n);
        }
    }

    fn seek_time(&mut self, t: f64, accurate: bool) {
        if let Some(info) = &self.info {
            let i = info.time_to_frame(t);
            self.seek_index(i, accurate);
        }
    }

    fn seek_index(&mut self, idx: u64, accurate: bool) {
        let Some(info) = &self.info else { return };
        let idx = idx.min(info.nb_frames.saturating_sub(1));
        if idx != self.index {
            self.override_view = None;
        }
        self.index = idx;
        if self.playing {
            self.stop_playback();
            self.play();
            return;
        }
        self.pending_seek = Some((idx, accurate));
        if self.seek_reader.is_some() && self.seek_accurate {
            // Accurate seeks can take a while; abandon it for the newer request.
            self.close_seek(true);
        }
        if self.seek_reader.is_none() {
            self.start_seek();
        }
    }

    fn start_seek(&mut self) {
        let (Some(info), Some((idx, accurate))) = (self.info.clone(), self.pending_seek.take()) else { return };
        self.seek_accurate = accurate;
        match Reader::open(&info, idx, self.lens_px(), self.decode, Some(1), 2, accurate) {
            Ok(r) => self.seek_reader = Some(r),
            Err(e) => self.status(format!("Decode error: {e}"), 8),
        }
    }

    fn poll_seek(&mut self) {
        let Some(r) = &self.seek_reader else { return };
        let f = poll(r);
        if let Poll::Empty = f {
            return;
        }
        let err = r.error();
        if let Some(mut r) = self.seek_reader.take() {
            r.close();
        }
        match f {
            Poll::Frame(f) => self.viewer.show_frame(f),
            _ => {
                if !err.is_empty() {
                    self.status(format!("Decode error: {err}"), 8);
                }
            }
        }
        if self.pending_seek.is_some() {
            self.start_seek();
        }
    }

    fn close_seek(&mut self, keep_pending: bool) {
        if let Some(mut r) = self.seek_reader.take() {
            r.close();
        }
        if !keep_pending {
            self.pending_seek = None;
        }
    }

    fn set_muted(&mut self, on: bool) {
        self.settings.muted = on;
        self.settings.save();
        self.audio.set_muted(on);
        if !on && self.playing {
            if let Some(info) = self.info.as_ref().filter(|i| i.has_audio) {
                self.audio.start(&info.path, self.time());
            }
        }
    }

    // ================================================================== view state
    fn active_clip(&self) -> Option<&Clip> {
        let t = self.time();
        if let Some(c) = self.selected_id.as_deref().and_then(|id| self.project.clip_by_id(id)) {
            if c.contains(t) {
                return Some(c);
            }
        }
        self.project.clips_at(t).into_iter().next()
    }

    /// (view, projection, source) shown at the playhead; source is "unsaved", "clip" or "free".
    fn current_view(&self) -> (View, Projection, &'static str) {
        let clip = self.active_clip();
        let proj = clip.map_or(Projection::Rectilinear, |c| c.projection);
        if let Some(v) = self.override_view {
            return (v, proj, "unsaved");
        }
        if let Some(c) = clip.filter(|c| !c.keyframes.is_empty()) {
            return (c.view_at(self.time()), proj, "clip");
        }
        (self.free_view, proj, "free")
    }

    fn sync_view(&mut self) {
        let Some(info) = self.info.clone() else { return };
        let (mut view, proj, src) = self.current_view();
        if proj != Projection::Equirect {
            let (lo, hi) = proj.fov_limits();
            view.fov = view.fov.clamp(lo, hi);
        }
        self.viewer.set_view(view, proj);
        let mut lines =
            vec![format!("Yaw {:7.1}°   Pitch {:6.1}°   Roll {:6.1}°   FOV {:5.1}°", view.yaw, view.pitch, view.roll, view.fov)];
        match self.active_clip() {
            Some(c) => {
                let on_key = c.keyframe_near(self.time(), 0.5 / info.fps.as_f64()).is_some();
                let name = if proj == Projection::Equirect { "360°" } else { proj.name() };
                let state = if on_key {
                    " · on keyframe"
                } else if !c.keyframes.is_empty() {
                    " · keyframed"
                } else {
                    " · no keyframes yet"
                };
                lines.push(format!("{} · {name}{state}", c.name));
            }
            None => lines.push("Free look (not in a clip)".into()),
        }
        self.viewer.hud_lines = lines;
        self.viewer.badge =
            if src == "unsaved" { "Unsaved view – press K to keyframe, Esc to discard".into() } else { String::new() };
    }

    fn on_view_edited(&mut self, v: View) {
        if self.active_clip().is_some_and(|c| !c.keyframes.is_empty()) {
            self.override_view = Some(v);
        } else {
            self.free_view = v;
            self.override_view = None;
        }
    }

    fn apply_view_change(&mut self, f: impl FnOnce(&mut View)) {
        let (mut v, _, _) = self.current_view();
        f(&mut v);
        self.on_view_edited(v);
    }

    fn zoom(&mut self, factor: f64) {
        let (_, proj, _) = self.current_view();
        let (lo, hi) = proj.fov_limits();
        self.apply_view_change(|v| v.fov = (v.fov * factor).clamp(lo, hi));
    }

    fn update_stab(&mut self) {
        self.viewer.level = self.project.level;
        self.viewer.stab = match &self.motion {
            Ok(m) if !self.project.stab.is_off() => Some(Arc::new(Stabilizer::new(m, &self.project.stab, &self.project.level))),
            _ => None,
        };
    }

    /// Change the stabilisation, keeping each view pointed at the same thing.
    fn set_stab(&mut self, new: StabSettings) {
        let old = self.project.stab;
        let Some(info) = self.info.clone().filter(|_| new != old) else { return };
        let (old_stab, level) = (self.viewer.stab.clone(), self.project.level);
        let view = self.current_view().0;
        self.project.stab = new;
        self.settings.stab = new;
        self.settings.save();
        self.update_stab();
        self.mark_dirty();
        if (old.mode, old.horizon) == (new.mode, new.horizon) {
            return; // smoothness or rolling shutter: views stay relative to the (slightly different) smoothed heading
        }
        let new_stab = self.viewer.stab.clone();
        let base = |s: &Option<Arc<Stabilizer>>, i: u64| s.as_ref().map_or(level, |s| s.base(i));
        let conv = |v: &View, i: u64, equirect: bool| {
            let m = mul(&transpose(&base(&new_stab, i)), &mul(&base(&old_stab, i), &v.matrix()));
            let mut out = view_from_matrix(&m, v.fov);
            if new.horizon && !old.horizon {
                out.roll = 0.0;
                if equirect {
                    out.pitch = 0.0; // a level sphere, not just a level view
                }
            }
            out
        };
        self.free_view = conv(&view, self.index, false);
        self.override_view = None;
        for clip in &mut self.project.clips {
            let equirect = clip.projection == Projection::Equirect;
            let mut prev: Option<(f64, f64)> = None; // yaw before and after
            for k in &mut clip.keyframes {
                let was = k.view.yaw;
                let mut v = conv(&k.view, info.time_to_frame(k.t), equirect);
                if let Some((was0, now0)) = prev {
                    // Same number of turns between keyframes as before.
                    let expect = now0 + was - was0;
                    v.yaw = expect + wrap180(v.yaw - expect);
                }
                prev = Some((was, v.yaw));
                k.view = v;
            }
        }
    }

    fn ask_set_level(&mut self) {
        if self.info.is_none() {
            return;
        }
        if self.viewer.stab.is_some() && self.project.stab.horizon {
            return self.status("Horizon lock already keeps the picture level.", 5);
        }
        self.dialog = Some(Dialog::Confirm {
            title: "Set level".into(),
            text: "The current view becomes the reference for “level”: its horizon is treated as horizontal and \
                   yaw then pans around true vertical.\n\nTip: first aim at the horizon and roll (Shift-drag) \
                   until it is straight. Existing keyframes keep their framing."
                .into(),
            what: Confirm::SetLevel,
        });
    }

    fn stab_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Stabilisation");
        if let (Some(_), Err(e)) = (&self.info, &self.motion) {
            ui.label(RichText::new(format!("Unavailable: {e}.")).weak());
            return;
        }
        let mut s = self.project.stab;
        ui.add_enabled_ui(self.info.is_some(), |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut s.mode, StabMode::Off, "Off").on_hover_text("Leave camera shake in");
                ui.selectable_value(&mut s.mode, StabMode::Smooth, "Smooth")
                    .on_hover_text("Remove shake, and follow the camera when it turns");
                ui.selectable_value(&mut s.mode, StabMode::Lock, "Lock direction")
                    .on_hover_text("Keep facing the same way however the camera turns");
                ui.separator();
                ui.checkbox(&mut s.horizon, "Horizon lock")
                    .on_hover_text("Keep the horizon level; dragging then turns around true vertical and never tilts the picture");
            });
            ui.checkbox(&mut s.rolling_shutter, "Rolling shutter correction")
                .on_hover_text("Undo the skew and wobble of fast turns: each sensor reads its rows one after another");
            if s.mode == StabMode::Smooth {
                ui.horizontal(|ui| {
                    ui.label("Smoothness");
                    // Applied on release: recalculating a long video takes a moment.
                    let mut v = self.smoothness_drag.unwrap_or(s.smoothness);
                    let r = ui.add(
                        egui::Slider::new(&mut v, StabSettings::SMOOTHNESS)
                            .logarithmic(true)
                            .fixed_decimals(1)
                            .suffix(" s")
                            .update_while_editing(false),
                    );
                    if r.is_pointer_button_down_on() || r.dragged() {
                        self.smoothness_drag = Some(v);
                    } else {
                        self.smoothness_drag = None;
                        s.smoothness = v;
                    }
                });
            }
        });
        self.set_stab(s);
    }

    /// Keep every keyframe's picture identical after the level rotation changed.
    fn reexpress_keyframes(&mut self, old: &ext360_core::Mat3) {
        let conv = mul(&transpose(&self.project.level), old);
        for clip in &mut self.project.clips {
            let mut prev: Option<f64> = None;
            for k in &mut clip.keyframes {
                let mut v = view_from_matrix(&mul(&conv, &k.view.matrix()), k.view.fov);
                if let Some(p) = prev {
                    v.yaw = p + ((v.yaw - p + 180.0).rem_euclid(360.0) - 180.0);
                }
                prev = Some(v.yaw);
                k.view = v;
            }
        }
    }

    fn set_level_from_view(&mut self) {
        let (view, _, _) = self.current_view();
        let old = self.project.level;
        let new_view = self.project.set_level_from_view(&view);
        self.reexpress_keyframes(&old);
        self.free_view = new_view;
        self.override_view = None;
        self.update_stab();
        self.mark_dirty();
    }

    fn clear_level(&mut self) {
        if self.info.is_none() {
            return;
        }
        let (view, _, _) = self.current_view();
        let old = self.project.level;
        self.free_view = self.project.clear_level(&view);
        self.reexpress_keyframes(&old);
        self.override_view = None;
        self.update_stab();
        self.mark_dirty();
    }

    // ================================================================== clips & keyframes
    fn select_clip(&mut self, id: Option<String>) {
        if id == self.selected_id {
            return;
        }
        self.selected_id = id;
        self.selected_key = None;
        self.override_view = None;
        let start = self.selected_id.as_deref().and_then(|id| self.project.clip_by_id(id)).filter(|c| !c.contains(self.time())).map(|c| c.start);
        if let Some(s) = start {
            self.seek_time(s, true);
        }
    }

    fn mark_in_here(&mut self) {
        if self.info.is_some() {
            let t = self.time();
            self.mark_in = Some(t);
            if self.mark_out.is_some_and(|o| o <= t) {
                self.mark_out = None;
            }
        }
    }

    fn mark_out_here(&mut self) {
        if self.info.is_some() {
            let t = self.time();
            self.mark_out = Some(t);
            if self.mark_in.is_some_and(|i| i >= t) {
                self.mark_in = None;
            }
        }
    }

    fn add_clip(&mut self) {
        let Some(info) = self.info.clone() else { return };
        let t = self.time();
        let start = self.mark_in.unwrap_or(t);
        let end = self.mark_out.unwrap_or((start + 10.0).min(info.duration));
        if end - start < 2.0 / info.fps.as_f64() {
            self.status("Clip would be empty — set In (I) and Out (O) marks first.", 5);
            return;
        }
        let (view, _, _) = self.current_view();
        let mut clip = Clip::new(self.project.new_clip_name(), info.snap(start), info.snap(end));
        clip.keyframes.push(Keyframe::new(clip.start, view, Easing::Smooth));
        let (id, name, cstart) = (clip.id.clone(), clip.name.clone(), clip.start);
        self.project.clips.push(clip);
        self.project.clips.sort_by(|a, b| a.start.total_cmp(&b.start));
        self.mark_in = None;
        self.mark_out = None;
        self.selected_id = Some(id);
        self.selected_key = Some(0);
        self.override_view = None;
        self.mark_dirty();
        self.seek_time(cstart, true);
        self.status(format!("Added {name}. Move the playhead, set a new view and press K to add a transition."), 6);
    }

    fn delete_clip(&mut self, confirmed: bool) {
        let Some(clip) = self.selected_id.as_deref().and_then(|id| self.project.clip_by_id(id)) else { return };
        if !confirmed && clip.keyframes.len() > 1 {
            let text = format!("Delete “{}” and its {} keyframes?", clip.name, clip.keyframes.len());
            let what = Confirm::DeleteClip(clip.id.clone());
            self.dialog = Some(Dialog::Confirm { title: "Delete clip".into(), text, what });
            return;
        }
        let id = clip.id.clone();
        self.project.clips.retain(|c| c.id != id);
        self.selected_id = None;
        self.selected_key = None;
        self.mark_dirty();
    }

    fn set_keyframe(&mut self) {
        let Some(info) = self.info.clone() else { return };
        let Some(id) = self.active_clip().map(|c| c.id.clone()) else {
            self.status("The playhead isn't inside a clip — add a clip first (I, O, then C).", 5);
            return;
        };
        let (view, _, _) = self.current_view();
        let t = self.time();
        let clip = self.project.clips.iter_mut().find(|c| c.id == id).unwrap();
        let kt = clip.set_keyframe(t, view, 0.5 / info.fps.as_f64()).t;
        let idx = clip.keyframes.iter().position(|k| k.t == kt).unwrap_or(0);
        self.selected_id = Some(id);
        self.selected_key = Some(idx);
        self.override_view = None;
        self.mark_dirty();
    }

    fn delete_keyframe(&mut self) {
        let Some(info) = self.info.clone() else { return };
        let t = self.time();
        let sel_key = self.selected_key;
        let Some(clip) = self.project.clips.iter_mut().find(|c| Some(&c.id) == self.selected_id.as_ref()) else { return };
        if clip.keyframes.is_empty() {
            return;
        }
        let row = sel_key
            .filter(|&r| r < clip.keyframes.len())
            .or_else(|| {
                let tol = 0.5 / info.fps.as_f64();
                clip.keyframes.iter().position(|k| (k.t - t).abs() <= tol)
            });
        let Some(row) = row else {
            self.status("Select a keyframe (or put the playhead on one) to delete it.", 4);
            return;
        };
        clip.keyframes.remove(row);
        self.selected_key = None;
        self.mark_dirty();
    }

    fn on_clip_changed(&mut self) {
        self.mark_dirty();
        self.project.clips.sort_by(|a, b| a.start.total_cmp(&b.start));
        self.viewer.aspect = self.project.export.width as f64 / self.project.export.height.max(1) as f64;
    }

    fn on_key_moved(&mut self, id: &str, idx: usize, t: f64) {
        let Some(clip) = self.project.clips.iter_mut().find(|c| c.id == id) else { return };
        if idx >= clip.keyframes.len() {
            return;
        }
        clip.keyframes[idx].t = t;
        let moved = clip.keyframes[idx];
        clip.sort();
        self.selected_key = clip.keyframes.iter().position(|k| k.t == moved.t && k.view == moved.view);
        self.mark_dirty();
        self.seek_time(t, false);
    }

    fn goto_key(&mut self, idx: usize) {
        let t = self.selected_id.as_deref().and_then(|id| self.project.clip_by_id(id)).and_then(|c| c.keyframes.get(idx)).map(|k| k.t);
        if let Some(t) = t {
            self.selected_key = Some(idx);
            self.override_view = None;
            self.seek_time(t, true);
        }
    }

    fn jump_key(&mut self, dir: i32) {
        let Some(info) = self.info.clone() else { return };
        let clip = self.active_clip().or_else(|| self.selected_id.as_deref().and_then(|id| self.project.clip_by_id(id)));
        let Some(clip) = clip.filter(|c| !c.keyframes.is_empty()) else { return };
        let (t, eps) = (self.time(), 0.5 / info.fps.as_f64());
        let found = if dir > 0 {
            clip.keyframes.iter().position(|k| k.t > t + eps)
        } else {
            clip.keyframes.iter().rposition(|k| k.t < t - eps)
        };
        if let Some(i) = found {
            let id = clip.id.clone();
            if Some(&id) != self.selected_id.as_ref() {
                self.select_clip(Some(id));
            }
            self.goto_key(i);
        }
    }

    // ================================================================== export
    /// Reload the export panel from the project's export settings.
    fn sync_export_panel(&mut self) {
        self.export_panel = ExportPanel::new(&self.settings, &self.project, self.decode.pipe_hw());
    }

    fn export_clips(&mut self) {
        if self.info.is_none() || self.export.is_some() {
            return;
        }
        self.export_panel.store(&mut self.settings, &mut self.project.export);
        self.settings.save();
        let ids = self.export_panel.clip_ids(&self.project, self.selected_id.as_deref());
        if let Some(e) = self.export_panel.validate(&self.project, &ids) {
            self.export_panel.error = e;
            return;
        }
        self.export_panel.error.clear();
        self.start_clip_export(ids);
    }

    fn export_full(&mut self) {
        // A photo has no "whole video".
        if self.info.as_ref().is_none_or(|i| i.photo) {
            return;
        }
        let has_marks = self.mark_in.is_some() && self.mark_out.is_some();
        self.dialog = Some(Dialog::ExportVideo(Box::new(ExportVideoDialog::new(&self.settings.video_export, &self.project, has_marks, self.decode.pipe_hw()))));
    }

    fn start_clip_export(&mut self, ids: Vec<String>) {
        let info = self.info.clone().unwrap();
        let s = self.project.export.clone();
        let out_dir = PathBuf::from(&s.out_dir);
        if let Err(e) = std::fs::create_dir_all(&out_dir) {
            return self.error("Export failed", format!("{}: {e}", out_dir.display()));
        }
        let stem = Path::new(&self.project.source).file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let ext = media::container_ext(&s.encoder, s.audio);
        let mut jobs = Vec::new();
        let mut used = std::collections::HashSet::new();
        let equi_w = self.export_panel.equirect_width();
        for id in &ids {
            let Some(clip) = self.project.clip_by_id(id) else { continue };
            let safe = render::safe_name(&clip.name).unwrap_or_else(|| clip.id.clone());
            let mut out = out_dir.join(format!("{stem}_{safe}{ext}"));
            let mut n = 2;
            while used.contains(&out) {
                out = out_dir.join(format!("{stem}_{safe}_{n}{ext}"));
                n += 1;
            }
            used.insert(out.clone());
            let (w, h) = if clip.projection == Projection::Equirect {
                (equi_w, equi_w / 2)
            } else {
                (s.width, s.height)
            };
            jobs.push(render::ClipJob {
                clip: clip.clone(),
                out_path: out,
                width: w,
                height: h,
                encoder: s.encoder.clone(),
                quality: s.quality,
                full_res: s.full_res_decode,
                level: Some(self.project.level),
                stab: self.viewer.stab.clone(),
                decode: self.decode,
                prores_profile: s.prores_profile.clone(),
                audio: s.audio,
            });
        }
        let join = if s.join && jobs.len() > 1 {
            let kinds: std::collections::HashSet<bool> =
                jobs.iter().map(|j| j.clip.projection == Projection::Equirect).collect();
            if kinds.len() == 1 {
                Some(out_dir.join(format!("{stem}_edit{ext}")))
            } else {
                self.status("Skipping the joined video: 360° and flat clips can't be joined.", 8);
                None
            }
        } else {
            None
        };
        let _ = info;
        let existing: Vec<_> = jobs.iter().map(|j| &j.out_path).filter(|p| p.exists()).collect();
        if let Some(first) = existing.first() {
            let text = format!("{} file(s) already exist, e.g.\n{}\n\nOverwrite them?", existing.len(), first.display());
            self.pending_export = Some(PendingExport::Clips { jobs, join });
            self.dialog = Some(Dialog::Confirm { title: "Overwrite?".into(), text, what: Confirm::OverwriteClips });
        } else {
            self.start_export(PendingExport::Clips { jobs, join });
        }
    }

    fn video_dialog_accepted(&mut self, dlg: ExportVideoDialog) {
        self.settings.video_export = dlg.remember();
        self.settings.save();
        let info = self.info.clone().unwrap();
        let out = PathBuf::from(dlg.path.trim());
        let job = match dlg.mode {
            VideoMode::Remux => None,
            VideoMode::Equirect => {
                // Only the heading comes from the view; the horizon comes from the project's level.
                let yaw = if dlg.use_view { self.current_view().0.yaw } else { 0.0 };
                let view = View { yaw, pitch: 0.0, roll: 0.0, fov: 360.0 };
                let (start, end) = match (self.mark_in, self.mark_out) {
                    (Some(a), Some(b)) if dlg.marks_only => (a, Some(b)),
                    _ => (0.0, None),
                };
                let clip = render::full_equirect_clip(&info, view, start, end);
                Some(Box::new(render::ClipJob {
                    clip,
                    out_path: out.clone(),
                    width: dlg.equi_width,
                    height: dlg.equi_width / 2,
                    encoder: dlg.enc.encoder.clone(),
                    quality: dlg.enc.quality,
                    full_res: true,
                    level: Some(self.project.level),
                    stab: self.viewer.stab.clone(),
                    decode: self.decode,
                    prores_profile: dlg.enc.prores_profile.clone(),
                    audio: dlg.enc.audio,
                }))
            }
        };
        let pending = PendingExport::Video { mode: dlg.mode, out: out.clone(), job };
        if out.exists() {
            self.pending_export = Some(pending);
            let text = format!("{} exists. Overwrite it?", out.display());
            self.dialog = Some(Dialog::Confirm { title: "Overwrite?".into(), text, what: Confirm::OverwriteVideo });
        } else {
            self.start_export(pending);
        }
    }

    fn start_export(&mut self, pending: PendingExport) {
        let info = self.info.clone().unwrap();
        self.stop_playback();
        self.close_seek(false);
        let progress = Arc::new(Mutex::new(Progress { title: String::new(), done: 0, total: 1, msg: String::new() }));
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let (p2, c2) = (progress.clone(), cancel.clone());
        std::thread::spawn(move || {
            let cb = |title: &str| {
                let p = p2.clone();
                let c = c2.clone();
                let title = title.to_string();
                move |done: u64, total: u64, msg: &str| -> bool {
                    let mut g = p.lock().unwrap();
                    g.title = title.clone();
                    g.done = done;
                    g.total = total;
                    g.msg = msg.to_string();
                    !c.load(Ordering::Relaxed)
                }
            };
            let res: anyhow::Result<(Vec<PathBuf>, Option<String>)> = (|| match pending {
                PendingExport::Clips { jobs, join } => {
                    let mut rdr = render::new_renderer()?;
                    let mut outs = Vec::new();
                    let n = jobs.len();
                    for (i, job) in jobs.into_iter().enumerate() {
                        let mut f = cb(&format!("Exporting {} ({}/{n})", job.clip.name, i + 1));
                        render::render_clip(&info, &job, &mut f, Some(&mut rdr))?;
                        outs.push(job.out_path);
                    }
                    let mut note = None;
                    if let Some(j) = join {
                        let f = cb("Joining clips");
                        f(0, 1, "Joining clips (stream copy)…");
                        match media::concat_files(&outs, &j) {
                            Ok(()) => outs.push(j),
                            Err(e) => note = Some(format!("Joining failed: {e:#}")),
                        }
                    }
                    Ok((outs, note))
                }
                PendingExport::Video { mode: VideoMode::Remux, out, .. } => {
                    let mut f = cb("Lossless remux (stream copy)");
                    render::run_remux(&info, &out, &mut f)?;
                    Ok((vec![out], None))
                }
                PendingExport::Video { job, out, .. } => {
                    let job = job.unwrap();
                    let mut f = cb("Rendering 360° video");
                    render::render_clip(&info, &job, &mut f, None)?;
                    Ok((vec![out], None))
                }
            })();
            let outcome = match res {
                Ok((outs, note)) => ExportOutcome::Done(outs, note),
                Err(e) if e.is::<render::Cancelled>() => ExportOutcome::Cancelled,
                Err(e) => ExportOutcome::Failed(format!("{e:#}")),
            };
            let _ = tx.send(outcome);
        });
        self.export = Some(ExportTask { progress, cancel, result: rx });
    }

    fn poll_export(&mut self) {
        let Some(task) = &self.export else { return };
        let Ok(outcome) = task.result.try_recv() else { return };
        self.export = None;
        if matches!(self.dialog, Some(Dialog::Confirm { what: Confirm::StopExport, .. })) {
            self.dialog = None;
        }
        match outcome {
            ExportOutcome::Done(outs, note) => {
                let mut text = format!("Wrote:\n{}", outs.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join("\n"));
                if let Some(n) = note {
                    text.push_str(&format!("\n\n{n}"));
                }
                self.info_box("Export finished", text);
            }
            ExportOutcome::Cancelled => self.status("Export cancelled.", 5),
            ExportOutcome::Failed(e) => self.error("Export failed", e),
        }
        self.seek_index(self.index, true);
    }

    // ================================================================== keyboard
    fn shortcuts(&mut self, ctx: &egui::Context) {
        if self.dialog.is_some() || self.export.is_some() {
            return;
        }
        let none = Modifiers::NONE;
        let shift = Modifiers::SHIFT;
        let ctrl = Modifiers::COMMAND;
        let hit = |m: Modifiers, k: Key| ctx.input_mut(|i| i.consume_shortcut(&KeyboardShortcut::new(m, k)));
        // File shortcuts work even while typing in a field.
        if hit(ctrl | shift, Key::O) {
            return self.request(After::OpenProjectDialog);
        }
        if hit(ctrl, Key::O) {
            return self.request(After::OpenVideoDialog);
        }
        if hit(ctrl | shift, Key::S) {
            self.save_project(true);
            return;
        }
        if hit(ctrl, Key::S) {
            self.save_project(false);
            return;
        }
        if hit(ctrl | shift, Key::E) {
            return self.export_full();
        }
        if hit(ctrl, Key::E) {
            return self.export_clips();
        }
        if hit(ctrl, Key::Q) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        // Tab is the overview shortcut, not focus navigation: undo the focus move egui made for it.
        if ctx.input_mut(|i| i.consume_key(none, Key::Tab)) {
            drop_focus(ctx);
            self.viewer.overview = !self.viewer.overview;
            return;
        }
        if ctx.wants_keyboard_input() {
            return;
        }
        // Buttons and menus must not keep keyboard focus here: Tab/Space are editor shortcuts,
        // and a focused button would otherwise be "clicked" by Space.
        drop_focus(ctx);
        let hit = |m: Modifiers, k: Key| ctx.input_mut(|i| i.consume_shortcut(&KeyboardShortcut::new(m, k)));
        if hit(none, Key::Space) {
            self.toggle_play();
        } else if hit(ctrl, Key::ArrowRight) {
            self.step_seconds(10.0);
        } else if hit(ctrl, Key::ArrowLeft) {
            self.step_seconds(-10.0);
        } else if hit(shift, Key::ArrowRight) {
            self.step_seconds(1.0);
        } else if hit(shift, Key::ArrowLeft) {
            self.step_seconds(-1.0);
        } else if hit(none, Key::ArrowRight) {
            self.step(1);
        } else if hit(none, Key::ArrowLeft) {
            self.step(-1);
        } else if hit(none, Key::Home) {
            self.seek_index(0, true);
        } else if hit(none, Key::End) {
            if let Some(n) = self.info.as_ref().map(|i| i.nb_frames) {
                self.seek_index(n.saturating_sub(1), true);
            }
        } else if hit(none, Key::I) {
            self.mark_in_here();
        } else if hit(none, Key::O) {
            self.mark_out_here();
        } else if hit(shift, Key::X) {
            self.mark_in = None;
            self.mark_out = None;
        } else if hit(none, Key::C) {
            self.add_clip();
        } else if hit(shift, Key::Delete) {
            self.delete_clip(false);
        } else if hit(none, Key::K) {
            self.set_keyframe();
        } else if hit(none, Key::Delete) {
            self.delete_keyframe();
        } else if hit(none, Key::OpenBracket) {
            self.jump_key(-1);
        } else if hit(none, Key::CloseBracket) {
            self.jump_key(1);
        } else if hit(none, Key::Escape) {
            self.override_view = None;
        } else if hit(none, Key::R) {
            self.apply_view_change(|v| *v = View { yaw: 0.0, pitch: 0.0, roll: 0.0, fov: 90.0 });
        } else if hit(none, Key::L) {
            self.apply_view_change(|v| v.roll = 0.0);
        } else if hit(none, Key::H) {
            self.ask_set_level();
        } else if hit(none, Key::Equals) || hit(shift, Key::Equals) || hit(none, Key::Plus) {
            self.zoom(0.85);
        } else if hit(none, Key::Minus) {
            self.zoom(1.0 / 0.85);
        } else if hit(ctrl, Key::Num0) {
            self.timeline.zoom_fit();
        }
    }

    // ================================================================== layout
    fn menus(&mut self, ui: &mut egui::Ui) {
        let has = self.info.is_some();
        let photo = self.info.as_ref().is_some_and(|i| i.photo);
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("File", |ui| {
                if ui.add(egui::Button::new("Open video or photo…").shortcut_text("Ctrl+O")).clicked() {
                    self.request(After::OpenVideoDialog);
                }
                if ui.add(egui::Button::new("Open project…").shortcut_text("Ctrl+Shift+O")).clicked() {
                    self.request(After::OpenProjectDialog);
                }
                if ui.add_enabled(has, egui::Button::new("Save project").shortcut_text("Ctrl+S")).clicked() {
                    self.save_project(false);
                }
                if ui.add_enabled(has, egui::Button::new("Save project as…").shortcut_text("Ctrl+Shift+S")).clicked() {
                    self.save_project(true);
                }
                ui.separator();
                if ui.add_enabled(has, egui::Button::new("Export clips").shortcut_text("Ctrl+E")).clicked() {
                    self.export_clips();
                }
                if ui
                    .add_enabled(has && !photo, egui::Button::new("Export full video (lossless MP4 / 360°)…").shortcut_text("Ctrl+Shift+E"))
                    .clicked()
                {
                    self.export_full();
                }
                ui.separator();
                if ui.add(egui::Button::new("Quit").shortcut_text("Ctrl+Q")).clicked() {
                    ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                }
            });
            ui.menu_button("Playback", |ui| {
                let items: [MenuItem; 9] = [
                    ("Play / pause", "Space", |a| a.toggle_play()),
                    ("Next frame", "→", |a| a.step(1)),
                    ("Previous frame", "←", |a| a.step(-1)),
                    ("Forward 1 s", "Shift+→", |a| a.step_seconds(1.0)),
                    ("Back 1 s", "Shift+←", |a| a.step_seconds(-1.0)),
                    ("Forward 10 s", "Ctrl+→", |a| a.step_seconds(10.0)),
                    ("Back 10 s", "Ctrl+←", |a| a.step_seconds(-10.0)),
                    ("Go to start", "Home", |a| a.seek_index(0, true)),
                    ("Go to end", "End", |a| {
                        if let Some(n) = a.info.as_ref().map(|i| i.nb_frames) {
                            a.seek_index(n.saturating_sub(1), true)
                        }
                    }),
                ];
                for (label, key, f) in items {
                    if ui.add_enabled(has, egui::Button::new(label).shortcut_text(key)).clicked() {
                        f(self);
                    }
                }
            });
            ui.menu_button("Clip", |ui| {
                let items: [MenuItem; 10] = [
                    ("Mark in", "I", |a| a.mark_in_here()),
                    ("Mark out", "O", |a| a.mark_out_here()),
                    ("Clear marks", "Shift+X", |a| {
                        a.mark_in = None;
                        a.mark_out = None
                    }),
                    ("Add clip from marks", "C", |a| a.add_clip()),
                    ("Delete clip", "Shift+Del", |a| a.delete_clip(false)),
                    ("Set keyframe at playhead", "K", |a| a.set_keyframe()),
                    ("Delete keyframe", "Del", |a| a.delete_keyframe()),
                    ("Previous keyframe", "[", |a| a.jump_key(-1)),
                    ("Next keyframe", "]", |a| a.jump_key(1)),
                    ("Discard unsaved view change", "Esc", |a| a.override_view = None),
                ];
                for (i, (label, key, f)) in items.into_iter().enumerate() {
                    if i == 5 {
                        ui.separator();
                    }
                    if ui.add_enabled(has, egui::Button::new(label).shortcut_text(key)).clicked() {
                        f(self);
                    }
                }
            });
            ui.menu_button("View", |ui| {
                if ui.add(egui::Button::selectable(self.viewer.overview, "360° overview").shortcut_text("Tab")).clicked() {
                    self.viewer.overview = !self.viewer.overview;
                }
                if ui.add_enabled(has, egui::Button::new("Reset view (straight ahead)").shortcut_text("R")).clicked() {
                    self.apply_view_change(|v| *v = View { yaw: 0.0, pitch: 0.0, roll: 0.0, fov: 90.0 });
                }
                if ui.add_enabled(has, egui::Button::new("Level horizon (roll 0)").shortcut_text("L")).clicked() {
                    self.apply_view_change(|v| v.roll = 0.0);
                }
                ui.separator();
                let manual = has && !(self.viewer.stab.is_some() && self.project.stab.horizon);
                if ui.add_enabled(manual, egui::Button::new("Set level from current view…").shortcut_text("H")).clicked() {
                    self.ask_set_level();
                }
                if ui.add_enabled(manual, egui::Button::new("Clear level (raw camera frame)")).clicked() {
                    self.clear_level();
                }
                ui.separator();
                if ui.add_enabled(has, egui::Button::new("Zoom in").shortcut_text("=")).clicked() {
                    self.zoom(0.85);
                }
                if ui.add_enabled(has, egui::Button::new("Zoom out").shortcut_text("-")).clicked() {
                    self.zoom(1.0 / 0.85);
                }
                if ui.add(egui::Button::new("Timeline: fit whole video").shortcut_text("Ctrl+0")).clicked() {
                    self.timeline.zoom_fit();
                }
                ui.separator();
                ui.menu_button("Video decoding", |ui| {
                    let cur = self.settings.hwaccel.clone();
                    for (name, label) in media::HWACCELS {
                        if ui.add(egui::Button::selectable(cur == name, label)).clicked() {
                            self.set_hwaccel(name);
                        }
                    }
                });
                ui.menu_button("Preview quality", |ui| {
                    for (px, label) in PREVIEW_SIZES {
                        if ui.add(egui::Button::selectable(self.settings.preview_px == px, label)).clicked() {
                            self.set_preview(px);
                        }
                    }
                });
            });
            ui.menu_button("Help", |ui| {
                if ui.button("Keyboard & mouse").clicked() {
                    self.info_box("Keyboard & mouse", HELP);
                }
            });
        });
    }

    fn transport(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button("⏮").on_hover_text("Previous frame (←), 1 s back (Shift+←)").clicked() {
                self.step(-1);
            }
            let play = if self.playing { "⏸" } else { "▶" };
            if ui.button(play).on_hover_text("Play / pause (Space)").clicked() {
                self.toggle_play();
            }
            if ui.button("⏭").on_hover_text("Next frame (→), 1 s forward (Shift+→)").clicked() {
                self.step(1);
            }
            let dur = self.info.as_ref().map_or(0.0, |i| i.duration);
            ui.label(RichText::new(format!("{} / {}   #{}", fmt_time(self.time(), true), fmt_time(dur, true), self.index)).monospace());
            ui.add_space(16.0);
            if ui.button("In (I)").clicked() {
                self.mark_in_here();
            }
            if ui.button("Out (O)").clicked() {
                self.mark_out_here();
            }
            if ui.button("Add clip (C)").clicked() {
                self.add_clip();
            }
            if ui.button("Keyframe (K)").clicked() {
                self.set_keyframe();
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.toggle_value(&mut self.viewer.overview, "360° overview (Tab)")
                    .on_hover_text("Show the whole sphere; click it to aim the view there");
                let mut muted = self.settings.muted;
                if ui.checkbox(&mut muted, "Mute").changed() {
                    self.set_muted(muted);
                }
                ui.checkbox(&mut self.loop_clip, "Loop clip")
                    .on_hover_text("While playing inside the selected clip, jump back to its start at the end");
            });
        });
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if let Some((msg, at, dur)) = &self.status {
                if at.elapsed() < *dur {
                    ui.label(msg);
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if let Some(info) = &self.info {
                    let render = self.viewer.device_name().map_or("unavailable".into(), |_| "Vulkan".to_string());
                    ui.label(format!("{} · decode: {} · render: {render}", info.describe(), self.decode.label()));
                }
            });
        });
    }

    fn dialogs(&mut self, ctx: &egui::Context) {
        // Export progress sits on top of everything else.
        if let Some(task) = &self.export {
            let (title, done, total, msg) = {
                let p = task.progress.lock().unwrap();
                (p.title.clone(), p.done, p.total, p.msg.clone())
            };
            let mut stop = false;
            egui::Modal::new(egui::Id::new("export_progress")).show(ctx, |ui| {
                ui.set_width(480.0);
                ui.heading(if title.is_empty() { "Exporting…" } else { &title });
                ui.label(&msg);
                ui.add(egui::ProgressBar::new(done as f32 / total.max(1) as f32).show_percentage());
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        stop = ui.button("Cancel").clicked();
                    });
                });
            });
            if stop && self.dialog.is_none() {
                self.dialog = Some(Dialog::Confirm {
                    title: "Stop export?".into(),
                    text: "Stop this export? The unfinished file is deleted.".into(),
                    what: Confirm::StopExport,
                });
            }
            ctx.request_repaint_after(Duration::from_millis(100));
        }

        let Some(dialog) = self.dialog.take() else { return };
        let mut keep = true;
        let mut next: Option<Deferred> = None;
        let dialog = match dialog {
            Dialog::Message { title, text, error } => {
                egui::Modal::new(egui::Id::new("message")).show(ctx, |ui| {
                    ui.set_max_width(560.0);
                    let h = RichText::new(&title).heading();
                    ui.label(if error { h.color(egui::Color32::LIGHT_RED) } else { h });
                    ui.add_space(4.0);
                    ui.label(&text);
                    ui.add_space(8.0);
                    if ui.button("OK").clicked() || ui.input(|i| i.key_pressed(Key::Enter) || i.key_pressed(Key::Escape)) {
                        keep = false;
                    }
                });
                Dialog::Message { title, text, error }
            }
            Dialog::Unsaved(after) => {
                egui::Modal::new(egui::Id::new("unsaved")).show(ctx, |ui| {
                    ui.heading("Unsaved changes");
                    ui.label("Save changes to the current project first?");
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        if ui.button("Save").clicked() {
                            keep = false;
                            let a = after.clone();
                            next = Some(Box::new(move |app: &mut App| {
                                if app.save_project(false) {
                                    app.run_after(a);
                                }
                            }));
                        }
                        if ui.button("Discard").clicked() {
                            keep = false;
                            let a = after.clone();
                            next = Some(Box::new(move |app: &mut App| {
                                app.dirty = false;
                                app.run_after(a);
                            }));
                        }
                        if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(Key::Escape)) {
                            keep = false;
                        }
                    });
                });
                Dialog::Unsaved(after)
            }
            Dialog::Confirm { title, text, what } => {
                let mut answer = None;
                egui::Modal::new(egui::Id::new("confirm")).show(ctx, |ui| {
                    ui.set_max_width(560.0);
                    ui.heading(&title);
                    ui.label(&text);
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        // "No" first and no Enter shortcut: an accidental key press must not confirm.
                        if ui.button("No").clicked() || ui.input(|i| i.key_pressed(Key::Escape)) {
                            answer = Some(false);
                        }
                        if ui.button("Yes").clicked() {
                            answer = Some(true);
                        }
                    });
                });
                if let Some(yes) = answer {
                    keep = false;
                    let w = what.clone();
                    next = Some(Box::new(move |app: &mut App| app.confirmed(w, yes)));
                }
                Dialog::Confirm { title, text, what }
            }
            Dialog::ExportVideo(mut dlg) => {
                match dlg.show(ctx) {
                    Some(true) => {
                        keep = false;
                        let d = (*dlg).clone();
                        next = Some(Box::new(move |app: &mut App| app.video_dialog_accepted(d)));
                    }
                    Some(false) => keep = false,
                    None => {}
                }
                Dialog::ExportVideo(dlg)
            }
        };
        if keep {
            self.dialog = Some(dialog);
        }
        if let Some(f) = next {
            f(self);
        }
    }

    fn confirmed(&mut self, what: Confirm, yes: bool) {
        match what {
            Confirm::DeleteClip(id) if yes => {
                if self.selected_id.as_deref() == Some(&id) {
                    self.delete_clip(true);
                }
            }
            Confirm::OverwriteClips | Confirm::OverwriteVideo => {
                if let Some(p) = self.pending_export.take() {
                    if yes {
                        self.start_export(p);
                    }
                }
            }
            Confirm::StopExport if yes => {
                if let Some(t) = &self.export {
                    t.cancel.store(true, Ordering::Relaxed);
                }
            }
            Confirm::SetLevel if yes => self.set_level_from_view(),
            _ => {}
        }
    }
}

/// Clear keyboard focus and cancel egui's arrow/Tab focus navigation for this frame:
/// those keys are editor shortcuts in the main window.
fn drop_focus(ctx: &egui::Context) {
    ctx.memory_mut(|m| {
        m.move_focus(egui::FocusDirection::None);
        if let Some(id) = m.focused() {
            m.surrender_focus(id);
        }
    });
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Closing: ask about unsaved changes, and never while exporting.
        if ctx.input(|i| i.viewport().close_requested()) && !self.allow_close {
            if self.export.is_some() {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                self.status("An export is running — cancel it first.", 5);
            } else if self.dirty {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                if self.dialog.is_none() {
                    self.dialog = Some(Dialog::Unsaved(After::Quit));
                }
            }
        }
        if self.allow_close {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        // Dropped files.
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect());
        if let Some(p) = dropped.into_iter().next() {
            if self.export.is_none() {
                self.open_path(p);
            }
        }

        if self.playing {
            self.tick();
            ctx.request_repaint();
        }
        if self.seek_reader.is_some() {
            self.poll_seek();
            ctx.request_repaint_after(Duration::from_millis(15));
        }
        self.poll_export();
        self.shortcuts(ctx);
        self.sync_view();
        ctx.send_viewport_cmd(egui::ViewportCommand::Title(self.title()));

        egui::TopBottomPanel::top("menu").show(ctx, |ui| self.menus(ui));
        egui::TopBottomPanel::bottom("status").show(ctx, |ui| self.status_bar(ui));
        egui::SidePanel::right("clips").default_width(540.0).min_width(380.0).show(ctx, |ui| {
            // Stabilisation at the top, export pinned to the bottom, clips and
            // transitions scrolling in between.
            egui::TopBottomPanel::top("stab").frame(egui::Frame::NONE).show_inside(ui, |ui| {
                self.stab_panel(ui);
                ui.add_space(4.0);
            });
            let enabled = self.info.is_some() && self.export.is_none();
            let pe = egui::TopBottomPanel::bottom("export").frame(egui::Frame::NONE).show_inside(ui, |ui| {
                self.export_panel.ui(ui, enabled)
            });
            if pe.inner.changed {
                self.export_panel.store(&mut self.settings, &mut self.project.export);
                self.settings.save();
                self.viewer.aspect = self.project.export.width as f64 / self.project.export.height.max(1) as f64;
                self.mark_dirty();
            }
            if pe.inner.export {
                self.export_clips();
            }
            let fps = self.info.as_ref().map_or(30.0, |i| i.fps.as_f64());
            let sel = self.selected_id.clone();
            let events = egui::CentralPanel::default()
                .frame(egui::Frame::NONE)
                .show_inside(ui, |ui| {
                    egui::ScrollArea::vertical().id_salt("clips_scroll").auto_shrink(false).show(ui, |ui| {
                        self.panel.ui(ui, &mut self.project.clips, sel.as_deref(), self.selected_key, fps)
                    })
                    .inner
                })
                .inner;
            for e in events {
                match e {
                    clip_panel::Event::SelectClip(id) => self.select_clip(id),
                    clip_panel::Event::ClipChanged => self.on_clip_changed(),
                    clip_panel::Event::KeyActivated(i) => self.goto_key(i),
                    clip_panel::Event::AddClip => self.add_clip(),
                    clip_panel::Event::DeleteClip => self.delete_clip(false),
                    clip_panel::Event::SetKeyframe => self.set_keyframe(),
                    clip_panel::Event::DeleteKeyframe => self.delete_keyframe(),
                }
            }
        });
        egui::TopBottomPanel::bottom("timeline").resizable(false).show(ctx, |ui| {
            ui.add_space(4.0);
            self.transport(ui);
            ui.add_space(4.0);
            let sel = self.selected_id.clone();
            let playhead = self.time();
            let events = self.timeline.ui(
                ui,
                timeline::State {
                    clips: &mut self.project.clips,
                    selected_id: sel.as_deref(),
                    selected_key: self.selected_key,
                    playhead,
                    mark_in: self.mark_in,
                    mark_out: self.mark_out,
                },
            );
            ui.add_space(4.0);
            for e in events {
                match e {
                    timeline::Event::Seek(t, fin) => self.seek_time(t, fin),
                    timeline::Event::SelectClip(id) => {
                        self.selected_id = Some(id);
                        self.selected_key = None;
                        self.override_view = None;
                    }
                    timeline::Event::ClipEdited => self.on_clip_changed(),
                    timeline::Event::KeyMoved(id, i, t) => self.on_key_moved(&id, i, t),
                    timeline::Event::KeyClicked(i) => self.goto_key(i),
                }
            }
        });
        egui::CentralPanel::default().frame(egui::Frame::NONE).show(ctx, |ui| {
            if let Some(v) = self.viewer.ui(ui) {
                self.on_view_edited(v);
            }
        });
        self.dialogs(ctx);
    }

    fn on_exit(&mut self) {
        self.stop_playback();
        self.close_seek(false);
        self.audio.stop();
        if let Some(t) = &self.export {
            t.cancel.store(true, Ordering::Relaxed);
        }
    }
}

/// The window icon (`assets/ext360.svg`, rendered at 256 px).
fn icon() -> Arc<egui::IconData> {
    Arc::new(eframe::icon_data::from_png_bytes(include_bytes!("../../assets/ext360.png")).unwrap_or_default())
}

pub fn run(open: Option<PathBuf>) -> anyhow::Result<()> {
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("360 Extractor")
            .with_app_id("ext360")
            .with_inner_size([1500.0, 920.0])
            .with_drag_and_drop(true)
            .with_icon(icon()),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    eframe::run_native("360 Extractor", opts, Box::new(move |cc| Ok(Box::new(App::new(cc, open)))))
        .map_err(|e| anyhow::anyhow!("{e}"))
}
