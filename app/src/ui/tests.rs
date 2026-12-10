//! Headless GUI test: drives the real editor with simulated input, rendered
//! off-screen through wgpu (no window is ever shown).
//!
//! Needs a sample file: `EXT360_SAMPLE=/path/to/video.insv cargo test -p ext360 gui -- --ignored`.
//! Screenshots go to `$EXT360_SHOTS` (default: the system temp dir).

use std::path::PathBuf;
use std::time::{Duration, Instant};

use egui::{Event, Key, Modifiers, PointerButton, Pos2};
use egui_kittest::kittest::Queryable;
use egui_kittest::Harness;

use ext360_core::gyro::StabMode;
use ext360_core::mat::{max_abs_diff, mul};

use super::App;

fn shots_dir() -> PathBuf {
    std::env::var_os("EXT360_SHOTS").map(PathBuf::from).unwrap_or_else(std::env::temp_dir)
}

/// Step the UI (letting background decoders run) until `done` holds.
fn step_until(h: &mut Harness<'_, App>, secs: f64, what: &str, done: impl Fn(&App) -> bool) {
    let t0 = Instant::now();
    while !done(h.state()) {
        assert!(t0.elapsed().as_secs_f64() < secs, "timed out waiting for {what}");
        h.step();
        std::thread::sleep(Duration::from_millis(15));
    }
    h.step();
}

fn shot(h: &mut Harness<'_, App>, name: &str) {
    let img = h.render().expect("render");
    let p = shots_dir().join(format!("ext360_{name}.png"));
    img.save(&p).expect("save screenshot");
    eprintln!("screenshot: {}", p.display());
}

fn drag(h: &mut Harness<'_, App>, from: Pos2, to: Pos2, button: PointerButton) {
    let m = Modifiers::NONE;
    h.event(Event::PointerMoved(from));
    h.event(Event::PointerButton { pos: from, button, pressed: true, modifiers: m });
    h.step();
    for i in 1..=10 {
        h.event(Event::PointerMoved(from + (to - from) * (i as f32 / 10.0)));
        h.step();
    }
    h.event(Event::PointerButton { pos: to, button, pressed: false, modifiers: m });
    h.step();
}

#[test]
#[ignore = "needs EXT360_SAMPLE and a Vulkan GPU"]
fn gui_edit_play_export() {
    let Some(sample) = std::env::var_os("EXT360_SAMPLE").map(PathBuf::from) else {
        eprintln!("EXT360_SAMPLE not set; skipping");
        return;
    };
    // Never touch the user's real settings, and keep the speakers quiet.
    let cfg = shots_dir().join("ext360_gui_cfg");
    std::fs::create_dir_all(cfg.join("ext360")).unwrap();
    std::fs::write(cfg.join("ext360/settings.json"), r#"{"muted": true, "preview_px": 1024}"#).unwrap();
    std::env::set_var("XDG_CONFIG_HOME", &cfg);

    let mut h = Harness::builder()
        .with_size([1500.0, 920.0])
        .wgpu()
        .build_eframe(|cc| App::new(cc, Some(sample.clone())));
    step_until(&mut h, 20.0, "first frame", |a| a.viewer.has_frame());
    let info = h.state().info.clone().expect("video opened");
    assert!(h.state().dialog.is_none(), "unexpected dialog after opening");
    shot(&mut h, "1_open");

    // Mark in, move 30 frames, mark out, add a clip.
    h.key_press(Key::I);
    h.step();
    for _ in 0..30 {
        h.key_press(Key::ArrowRight);
        h.step();
    }
    assert_eq!(h.state().index, 30);
    h.key_press(Key::O);
    h.step();
    h.key_press(Key::C);
    h.step();
    assert_eq!(h.state().project.clips.len(), 1, "clip added");
    let clip = h.state().project.clips[0].clone();
    assert!((clip.start - 0.0).abs() < 1e-9 && (clip.end - info.frame_to_time(30)).abs() < 1e-9);
    assert_eq!(clip.keyframes.len(), 1);
    step_until(&mut h, 10.0, "seek to clip start", |a| a.seek_reader.is_none() && a.index == 0);

    // Go to the end of the clip, look somewhere else (drag in the viewer), zoom, keyframe.
    for _ in 0..20 {
        h.key_press(Key::ArrowRight);
        h.step();
    }
    drag(&mut h, Pos2::new(500.0, 400.0), Pos2::new(300.0, 350.0), PointerButton::Primary);
    let v = h.state().current_view().0;
    assert!(v.yaw > 10.0, "drag turned the view right (yaw {})", v.yaw);
    assert!(h.state().override_view.is_some(), "edited view is pending");
    h.key_press(Key::Minus);
    h.step();
    h.key_press(Key::K);
    h.step();
    let clip = h.state().project.clips[0].clone();
    assert_eq!(clip.keyframes.len(), 2, "second keyframe");
    assert!(h.state().dirty);
    step_until(&mut h, 10.0, "frame after seek", |a| a.seek_reader.is_none());
    shot(&mut h, "2_keyframed");

    // Halfway between the keyframes the view is interpolated.
    for _ in 0..10 {
        h.key_press(Key::ArrowLeft);
        h.step();
    }
    let mid = h.state().current_view().0;
    assert!(mid.yaw > 0.0 && mid.yaw < clip.keyframes[1].view.yaw, "interpolated yaw {}", mid.yaw);

    // Stabilisation: on by default, and switching it keeps views pointed at the same thing.
    if h.state().motion.is_ok() {
        let stab = h.state().project.stab;
        assert!(stab.horizon && stab.rolling_shutter && stab.mode == StabMode::Smooth, "on for new videos");
        let aim = |a: &App, k: usize| {
            let c = &a.project.clips[0].keyframes[k];
            let base = a.viewer.stab.as_ref().map_or(a.project.level, |s| s.base(info.time_to_frame(c.t)));
            mul(&base, &c.view.matrix())
        };
        let before = [aim(h.state(), 0), aim(h.state(), 1)];
        h.get_by_label("Horizon lock").click();
        h.step();
        h.step();
        assert!(!h.state().project.stab.horizon);
        h.get_by_label("Off").click();
        h.step();
        h.step();
        let off = h.state().project.stab;
        assert!(off.mode == StabMode::Off && !off.horizon && off.rolling_shutter, "only rolling shutter left on");
        h.get_by_label("Rolling shutter correction").click();
        h.step();
        h.step();
        assert!(h.state().viewer.stab.is_none());
        for (k, b) in before.iter().enumerate() {
            assert!(max_abs_diff(b, &aim(h.state(), k)) < 1e-6, "keyframe {k} moved");
        }
        h.get_by_label("Smooth").click();
        h.step();
        h.get_by_label("Rolling shutter correction").click();
        h.step();
        h.get_by_label("Horizon lock").click();
        h.step();
        h.step();
        assert_eq!(h.state().project.stab, stab);
        for (k, b) in before.iter().enumerate() {
            assert!(max_abs_diff(b, &aim(h.state(), k)) < 1e-6, "keyframe {k} moved");
            assert_eq!(h.state().project.clips[0].keyframes[k].view.roll, 0.0);
        }
    }

    // 360° overview.
    h.key_press(Key::Tab);
    step_until(&mut h, 10.0, "overview", |a| a.seek_reader.is_none());
    assert!(h.state().viewer.overview);
    shot(&mut h, "3_overview");
    h.key_press(Key::Tab);
    h.step();

    // Playback advances in real time.
    h.key_press(Key::Home);
    step_until(&mut h, 10.0, "seek home", |a| a.seek_reader.is_none());
    h.key_press(Key::Space);
    h.step();
    let st = h.state();
    assert!(st.playing, "not playing: focus={:?} dialog={} index={} reader={}", h.ctx.memory(|m| m.focused()),
        st.dialog.is_some(), st.index, st.reader.is_some());
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_millis(1200) {
        h.step();
        std::thread::sleep(Duration::from_millis(10));
    }
    let idx = h.state().index;
    assert!(idx >= 15, "playback advanced to frame {idx}");
    h.key_press(Key::Space);
    h.step();
    assert!(!h.state().playing);

    // Save the project (path set directly: no file dialog in tests).
    let out = shots_dir().join("ext360_gui_out");
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(&out).unwrap();
    let proj_path = out.join("test.e360");
    h.state_mut().project.path = Some(proj_path.clone());
    h.key_press_modifiers(Modifiers::COMMAND, Key::S);
    h.step();
    assert!(proj_path.exists() && !h.state().dirty, "project saved");
    let loaded = ext360_core::project::Project::load(&proj_path).unwrap();
    assert_eq!(loaded.clips[0].keyframes.len(), 2);

    // Export the clip from the export panel.
    h.state_mut().settings.export.out_dir = out.to_string_lossy().into_owned();
    h.state_mut().settings.export.width = 640;
    h.state_mut().settings.export.height = 360;
    h.state_mut().settings.export.audio = ext360_core::AudioCodec::Pcm24;
    h.state_mut().sync_export_panel();
    h.step();
    h.step();
    shot(&mut h, "4_export_panel");
    h.get_by_label("Export clips (Ctrl+E)").click();
    h.step();
    h.step();
    assert!(h.state().export.is_some() || h.state().dialog.is_some(), "export started");
    step_until(&mut h, 120.0, "export to finish", |a| a.export.is_none());
    shot(&mut h, "5_export_done");
    let files: Vec<_> = std::fs::read_dir(&out).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).collect();
    let video = files.iter().find(|p| p.extension().is_some_and(|e| e == "mp4" || e == "mov")).expect("exported file");
    let probe = ext360_core::insv::ffprobe(video).unwrap();
    let s = &probe["streams"][0];
    assert_eq!((s["width"].as_u64(), s["height"].as_u64()), (Some(640), Some(360)));
    assert!(video.extension().is_some_and(|e| e == "mov"), "PCM audio goes in a .mov");
    if info.has_audio {
        let a = probe["streams"].as_array().unwrap().iter().find(|s| s["codec_type"] == "audio").expect("audio track");
        assert_eq!(a["codec_name"], "pcm_s24le");
    }
    let saved = crate::settings::Settings::load();
    assert_eq!((saved.export.width, saved.export.audio), (640, ext360_core::AudioCodec::Pcm24), "export choices remembered");
    assert_eq!(saved.export.out_dir, out.to_string_lossy(), "export folder remembered");
    eprintln!("exported {}", video.display());
}
