//! The whole-video export dialog, and the encoder controls it shares with the export panel.

use std::path::Path;

use egui::{RichText, Ui};
use ext360_core::project::{ExportSettings, Project};
use ext360_core::AudioCodec;
use ext360_media::{self as media, HwAccel};
use serde::{Deserialize, Serialize};

pub(super) const SIZE_PRESETS: [(&str, u32, u32); 8] = [
    ("1920 × 1080  (16:9 Full HD)", 1920, 1080),
    ("2560 × 1440  (16:9 QHD)", 2560, 1440),
    ("3840 × 2160  (16:9 4K UHD)", 3840, 2160),
    ("1080 × 1920  (9:16 vertical)", 1080, 1920),
    ("2160 × 3840  (9:16 vertical 4K)", 2160, 3840),
    ("1080 × 1080  (1:1 square)", 1080, 1080),
    ("2160 × 2160  (1:1 square 4K)", 2160, 2160),
    ("Custom", 0, 0),
];
pub(super) const EQUI_WIDTHS: [(&str, u32); 3] = [("7680 × 3840  (8K)", 7680), ("5760 × 2880  (6K)", 5760), ("3840 × 1920  (4K)", 3840)];

fn label(e: &str) -> String {
    media::encoder_label(e).unwrap_or(e).to_string()
}

/// Encoder, quality, ProRes profile and audio choice.
#[derive(Clone)]
pub struct EncoderBox {
    pub encoders: Vec<String>,
    pub encoder: String,
    pub quality: i32,
    pub prores_profile: String,
    pub audio: AudioCodec,
}

impl EncoderBox {
    pub(super) fn new(s: &ExportSettings, hw: HwAccel) -> Self {
        let encoders: Vec<String> = media::available_encoders().iter().map(|e| e.to_string()).collect();
        let encoder = if encoders.contains(&s.encoder) { s.encoder.clone() } else { media::default_encoder(Some(hw)).to_string() };
        EncoderBox { encoders, encoder, quality: s.quality, prores_profile: s.prores_profile.clone(), audio: s.audio }
    }

    pub fn extension(&self) -> &'static str {
        media::container_ext(&self.encoder, self.audio)
    }

    /// The error to show if the encoder can't make frames this big.
    pub(super) fn size_error(&self, w: u32, h: u32) -> Option<String> {
        let limit = media::max_frame_size(&self.encoder)?;
        (w.max(h) > limit).then(|| {
            format!(
                "{} is limited to {limit} px, but this export is {w} × {h}. Pick an HEVC encoder or a smaller size.",
                label(&self.encoder)
            )
        })
    }

    /// Returns true when the container (file extension) may have changed.
    pub(super) fn ui(&mut self, ui: &mut Ui, width: f32) -> bool {
        let before = self.extension();
        ui.label("Video encoder");
        egui::ComboBox::from_id_salt("encoder").width(width).selected_text(label(&self.encoder)).show_ui(ui, |ui| {
            for e in &self.encoders {
                ui.selectable_value(&mut self.encoder, e.clone(), label(e));
            }
        });
        ui.end_row();
        let prores = media::is_prores(&self.encoder);
        if prores {
            ui.label("ProRes profile");
            let label = media::PRORES_PROFILES.iter().find(|p| p.0 == self.prores_profile).map_or("422 HQ", |p| p.1);
            egui::ComboBox::from_id_salt("prores").width(width).selected_text(label).show_ui(ui, |ui| {
                for (key, label, _) in media::PRORES_PROFILES {
                    ui.selectable_value(&mut self.prores_profile, key.to_string(), label);
                }
            })
            .response
            .on_hover_text("422 HQ suits most editing. 4444 keeps full colour resolution. Proxy and LT make small files for offline editing.");
            ui.end_row();
        } else {
            ui.label("Quality");
            ui.horizontal(|ui| {
                // Reversed range: better quality (lower QP) to the right.
                #[allow(clippy::reversed_empty_ranges)]
                ui.add(egui::Slider::new(&mut self.quality, 32..=12).show_value(false));
                let q = self.quality;
                let tag = if q <= 18 {
                    "near-lossless, very large files"
                } else if q <= 22 {
                    "very high"
                } else if q <= 27 {
                    "high"
                } else {
                    "smaller files"
                };
                ui.label(format!("{q} ({tag})"));
            });
            ui.end_row();
        }
        ui.label("Audio");
        egui::ComboBox::from_id_salt("audio").width(width).selected_text(self.audio.label()).show_ui(ui, |ui| {
            for a in AudioCodec::ALL {
                ui.selectable_value(&mut self.audio, a, a.label());
            }
        })
        .response
        .on_hover_text("PCM is uncompressed (48 kHz, larger files) and is what most editing software prefers.");
        ui.end_row();
        if prores {
            ui.label("");
            let note = "ProRes is written as a 10-bit .mov (4:2:2, or 4:4:4 for the 4444 profiles); the profile sets the \
                        bitrate. Files are large: 422 HQ is about 880 Mbit/s at 4K.";
            ui.add(egui::Label::new(RichText::new(note).weak()).wrap());
            ui.end_row();
        }
        before != self.extension()
    }
}

fn buttons(ui: &mut Ui, ok: &str) -> Option<bool> {
    let mut r = None;
    ui.add_space(8.0);
    ui.horizontal(|ui| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button(ok).clicked() {
                r = Some(true);
            }
            if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                r = Some(false);
            }
        });
    });
    r
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VideoMode {
    Remux,
    Equirect,
}

/// The full-video dialog's last choices, used every time it opens.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VideoExportSettings {
    pub mode: VideoMode,
    pub width: u32,
    /// An encoder name, or "auto" for the best GPU encoder.
    pub encoder: String,
    pub quality: i32,
    pub prores_profile: String,
    pub audio: AudioCodec,
    pub centre_on_view: bool,
    pub marks_only: bool,
    /// Folder of the last export ("" = next to the video).
    pub folder: String,
}

impl Default for VideoExportSettings {
    fn default() -> Self {
        VideoExportSettings {
            mode: VideoMode::Remux,
            width: EQUI_WIDTHS[0].1,
            encoder: "auto".into(),
            quality: crate::render::EQUIRECT_QUALITY,
            prores_profile: "hq".into(),
            audio: AudioCodec::Copy,
            centre_on_view: true,
            marks_only: false,
            folder: String::new(),
        }
    }
}

/// Whole-file export: lossless remux, or a 360° equirectangular video.
#[derive(Clone)]
pub struct ExportVideoDialog {
    pub mode: VideoMode,
    pub equi_width: u32,
    pub enc: EncoderBox,
    pub use_view: bool,
    pub marks_only: bool,
    has_marks: bool,
    pub path: String,
    source: String,
    error: String,
}

impl ExportVideoDialog {
    /// The dialog with the last choices `s`, saving next to the video unless a folder was used before.
    pub fn new(s: &VideoExportSettings, project: &Project, has_marks: bool, hw: HwAccel) -> Self {
        let src = Path::new(&project.source);
        let name = src.file_name().unwrap_or_default();
        let path = if s.folder.is_empty() { src.to_path_buf() } else { Path::new(&s.folder).join(name) };
        let enc = ExportSettings {
            encoder: s.encoder.clone(),
            quality: s.quality,
            prores_profile: s.prores_profile.clone(),
            audio: s.audio,
            ..Default::default()
        };
        let mut dlg = ExportVideoDialog {
            mode: s.mode,
            equi_width: if EQUI_WIDTHS.iter().any(|e| e.1 == s.width) { s.width } else { EQUI_WIDTHS[0].1 },
            enc: EncoderBox::new(&enc, hw),
            use_view: s.centre_on_view,
            marks_only: s.marks_only && has_marks,
            has_marks,
            path: path.to_string_lossy().into_owned(),
            source: project.source.clone(),
            error: String::new(),
        };
        dlg.fix_path();
        dlg
    }

    /// The choices to use next time.
    pub fn remember(&self) -> VideoExportSettings {
        VideoExportSettings {
            mode: self.mode,
            width: self.equi_width,
            encoder: self.enc.encoder.clone(),
            quality: self.enc.quality,
            prores_profile: self.enc.prores_profile.clone(),
            audio: self.enc.audio,
            centre_on_view: self.use_view,
            // Off when there were no marks to use, so a stale choice isn't kept.
            marks_only: self.marks_only && self.has_marks,
            folder: Path::new(self.path.trim()).parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
        }
    }

    fn ext(&self) -> &'static str {
        if self.mode == VideoMode::Equirect {
            self.enc.extension()
        } else {
            ".mp4"
        }
    }

    /// Keep the file name's suffix and extension in step with the mode and encoder.
    fn fix_path(&mut self) {
        let p = Path::new(&self.path);
        let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let stem = stem.strip_suffix("_360").unwrap_or(&stem).to_string();
        let suffix = if self.mode == VideoMode::Equirect { "_360" } else { "" };
        let name = format!("{stem}{suffix}{}", self.ext());
        self.path = p.with_file_name(name).to_string_lossy().into_owned();
    }

    pub fn show(&mut self, ctx: &egui::Context) -> Option<bool> {
        let mut result = None;
        egui::Modal::new(egui::Id::new("export_video")).show(ctx, |ui| {
            ui.set_width(620.0);
            ui.heading("Export full video");
            let mode0 = self.mode;
            ui.radio_value(&mut self.mode, VideoMode::Remux, "Lossless MP4 (stream copy — no re-encoding)");
            ui.indent("remux_note", |ui| {
                ui.label(RichText::new(
                    "Copies the original HEVC video and AAC audio bit-for-bit into a standard MP4 and drops Insta360's \
                     proprietary trailer. VLC plays it, but the picture is the raw fisheye from each lens (track 1 = front, \
                     track 2 = rear): it is not stitched, so it won't be navigable as 360°.",
                ).weak());
            });
            ui.radio_value(&mut self.mode, VideoMode::Equirect, "360° video for VLC / YouTube (equirectangular)");
            ui.indent("equi_note", |ui| {
                ui.label(RichText::new(
                    "Stitches both lenses into one equirectangular picture and adds 360° metadata so VLC and YouTube let you \
                     look around. Stitching changes every pixel, so the video must be re-encoded (GPU HEVC at high quality \
                     by default); the audio is still stream-copied.",
                ).weak());
            });
            ui.add_space(6.0);
            let mut enc_changed = false;
            ui.add_enabled_ui(self.mode == VideoMode::Equirect, |ui| {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.label(RichText::new("360° options").strong());
                    egui::Grid::new("equi_opts").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                        ui.label("Frame size");
                        let label = EQUI_WIDTHS.iter().find(|e| e.1 == self.equi_width).map_or("", |e| e.0);
                        egui::ComboBox::from_id_salt("equi_w").width(320.0).selected_text(label).show_ui(ui, |ui| {
                            for (l, w) in EQUI_WIDTHS {
                                ui.selectable_value(&mut self.equi_width, w, l);
                            }
                        });
                        ui.end_row();
                        enc_changed = self.enc.ui(ui, 320.0);
                        ui.label("");
                        ui.checkbox(&mut self.use_view, "Centre the 360° picture on the current view's heading")
                            .on_hover_text("The horizon comes from horizon lock, or without it from View ▸ Set level (H).");
                        ui.end_row();
                        ui.label("");
                        ui.add_enabled(self.has_marks, egui::Checkbox::new(&mut self.marks_only, "Only export between the In and Out marks"));
                        ui.end_row();
                    });
                });
            });
            if mode0 != self.mode || enc_changed {
                self.fix_path();
            }
            ui.add_space(6.0);
            ui.label("Save as");
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut self.path).desired_width(500.0));
                if ui.button("Browse…").clicked() {
                    let ext = self.ext();
                    let p = Path::new(&self.path);
                    let (kind, e) = if ext == ".mov" { ("QuickTime movie", "mov") } else { ("MP4 video", "mp4") };
                    if let Some(mut p) = rfd::FileDialog::new()
                        .set_title("Save video")
                        .set_directory(p.parent().unwrap_or(Path::new("/")))
                        .set_file_name(p.file_name().unwrap_or_default().to_string_lossy())
                        .add_filter(kind, &[e])
                        .save_file()
                    {
                        if p.extension().and_then(|x| x.to_str()).map(str::to_lowercase).as_deref() != Some(e) {
                            p.set_extension(e);
                        }
                        self.path = p.to_string_lossy().into_owned();
                    }
                }
            });
            if !self.error.is_empty() {
                ui.colored_label(egui::Color32::LIGHT_RED, &self.error);
            }
            match buttons(ui, "Export") {
                Some(true) => {
                    let same = std::fs::canonicalize(self.path.trim()).ok() == std::fs::canonicalize(&self.source).ok()
                        && Path::new(self.path.trim()).exists();
                    if self.path.trim().is_empty() || same {
                        self.error = "Choose an output file (not the source video).".into();
                    } else if let Some(e) =
                        (self.mode == VideoMode::Equirect).then(|| self.enc.size_error(self.equi_width, self.equi_width / 2)).flatten()
                    {
                        self.error = e;
                    } else {
                        result = Some(true);
                    }
                }
                other => result = other,
            }
        });
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_dialog_reopens_with_last_choices() {
        let project = Project::new("/videos/VID_1.insv");
        let s = VideoExportSettings {
            mode: VideoMode::Equirect,
            width: 3840,
            quality: 18,
            audio: AudioCodec::Pcm24,
            centre_on_view: false,
            marks_only: true,
            folder: "/exports".into(),
            ..Default::default()
        };
        let dlg = ExportVideoDialog::new(&s, &project, true, HwAccel::None);
        assert_eq!(Path::new(&dlg.path).parent(), Some(Path::new("/exports")));
        assert!(dlg.path.contains("VID_1_360."), "{}", dlg.path);
        let again = dlg.remember();
        assert_eq!(VideoExportSettings { encoder: s.encoder.clone(), ..again.clone() }, s);

        // Without In/Out marks, "only between the marks" is off and not kept.
        let dlg = ExportVideoDialog::new(&s, &project, false, HwAccel::None);
        assert!(!dlg.marks_only && !dlg.remember().marks_only);

        // First use: remux, saved next to the video.
        let dlg = ExportVideoDialog::new(&VideoExportSettings::default(), &project, false, HwAccel::None);
        assert_eq!(dlg.path, "/videos/VID_1.mp4");
    }
}
