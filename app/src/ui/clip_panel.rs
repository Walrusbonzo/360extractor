//! Side panel: clip list, clip properties and the keyframe (view transition) table.

use egui::{Color32, DragValue, RichText, Ui};
use ext360_core::project::{Clip, Easing, Turn};
use ext360_core::Projection;

use super::timeline::fmt_time;

pub enum Event {
    SelectClip(Option<String>),
    /// Something about the clip changed (times, name, projection, keyframes).
    ClipChanged,
    /// Jump to keyframe index of the current clip.
    KeyActivated(usize),
    AddClip,
    DeleteClip,
    SetKeyframe,
    DeleteKeyframe,
}

fn ease_label(e: Easing) -> &'static str {
    match e {
        Easing::Smooth => "Smooth",
        Easing::Linear => "Linear",
        Easing::EaseIn => "Ease in",
        Easing::EaseOut => "Ease out",
        Easing::Hold => "Cut (hold)",
    }
}

fn turn_label(t: Turn) -> &'static str {
    match t {
        Turn::Auto => "Auto",
        Turn::Clockwise => "Clockwise ↻",
        Turn::Anticlockwise => "Anticlockwise ↺",
    }
}

const EASES: [Easing; 5] = [Easing::Smooth, Easing::Linear, Easing::EaseIn, Easing::EaseOut, Easing::Hold];

#[derive(Default)]
pub struct ClipPanel {
    name_buf: String,
    name_for: Option<String>,
}

fn clip_label(c: &Clip) -> String {
    let tag = if c.projection == Projection::Equirect { " · 360°" } else { "" };
    format!("{}   {} – {}{}", c.name, fmt_time(c.start, true), fmt_time(c.end, true), tag)
}

impl ClipPanel {
    pub fn ui(
        &mut self,
        ui: &mut Ui,
        clips: &mut [Clip],
        selected_id: Option<&str>,
        selected_key: Option<usize>,
        fps: f64,
    ) -> Vec<Event> {
        let mut ev = Vec::new();
        let fps = fps.max(1.0);
        ui.heading("Clips");
        egui::Frame::group(ui.style()).show(ui, |ui| {
            egui::ScrollArea::vertical().id_salt("clip_list").max_height(150.0).min_scrolled_height(110.0).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                if clips.is_empty() {
                    ui.label(RichText::new("No clips yet. Mark In (I) and Out (O), then Add clip (C).").weak());
                }
                for c in clips.iter() {
                    let sel = Some(c.id.as_str()) == selected_id;
                    if ui.selectable_label(sel, clip_label(c)).clicked() && !sel {
                        ev.push(Event::SelectClip(Some(c.id.clone())));
                    }
                }
            });
        });
        ui.horizontal(|ui| {
            if ui.button("Add clip (C)").on_hover_text("Create a clip from the In/Out marks (I / O), or 10 s from the playhead").clicked() {
                ev.push(Event::AddClip);
            }
            if ui.add_enabled(selected_id.is_some(), egui::Button::new("Delete")).clicked() {
                ev.push(Event::DeleteClip);
            }
        });
        ui.separator();

        let clip = selected_id.and_then(|id| clips.iter_mut().find(|c| c.id == id));
        let Some(clip) = clip else {
            ui.label(RichText::new("Select a clip to edit its timing and view keyframes.").weak());
            return ev;
        };
        let id = clip.id.clone();
        let mut changed = false;

        ui.heading("Clip");
        if self.name_for.as_deref() != Some(&id) {
            self.name_for = Some(id.clone());
            self.name_buf = clip.name.clone();
        }
        egui::Grid::new("clip_props").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
            ui.label("Name");
            let r = ui.text_edit_singleline(&mut self.name_buf);
            if r.lost_focus() {
                let n = self.name_buf.trim();
                if !n.is_empty() && n != clip.name {
                    clip.name = n.to_string();
                    changed = true;
                } else {
                    self.name_buf = clip.name.clone();
                }
            } else if !r.has_focus() && self.name_buf != clip.name {
                self.name_buf = clip.name.clone();
            }
            ui.end_row();

            let (mut s, mut e) = (clip.start, clip.end);
            ui.label("Start (s)");
            let rs = ui.add(DragValue::new(&mut s).speed(0.1).range(0.0..=1e7).max_decimals(3).min_decimals(3));
            ui.end_row();
            ui.label("End (s)");
            let re = ui.add(DragValue::new(&mut e).speed(0.1).range(0.0..=1e7).max_decimals(3).min_decimals(3));
            ui.end_row();
            if (rs.changed() || re.changed()) && (s != clip.start || e != clip.end) {
                if e <= s {
                    e = s + 1.0 / fps;
                }
                clip.start = (s * fps).round() / fps;
                clip.end = (e * fps).round() / fps;
                clip.clamp_keyframes();
                changed = true;
            }
            ui.label("Length");
            ui.label(fmt_time(clip.end - clip.start, true));
            ui.end_row();
            ui.label("Output");
            egui::ComboBox::from_id_salt("proj").selected_text(clip.projection.label()).width(260.0).show_ui(ui, |ui| {
                for p in Projection::ALL {
                    if ui.selectable_value(&mut clip.projection, p, p.label()).changed() {
                        changed = true;
                    }
                }
            });
            ui.end_row();
        });
        ui.separator();

        ui.heading("View keyframes");
        ui.label(
            RichText::new(
                "Set the view in the viewer, then add a keyframe. The view moves between keyframes using each keyframe's transition.",
            )
            .weak(),
        );
        let n = clip.keyframes.len();
        egui::Grid::new("keys_grid").num_columns(7).striped(true).spacing([8.0, 4.0]).show(ui, |ui| {
            for h in ["Time", "Yaw", "Pitch", "Roll", "FOV", "Transition", "Direction"] {
                ui.label(RichText::new(h).strong());
            }
            ui.end_row();
            let start = clip.start;
            for (r, k) in clip.keyframes.iter_mut().enumerate() {
                let sel = Some(r) == selected_key;
                let txt = RichText::new(fmt_time(k.t - start, true)).monospace();
                let txt = if sel { txt.color(Color32::from_rgb(255, 210, 90)) } else { txt };
                if ui.selectable_label(sel, txt).on_hover_text("Time from clip start. Drag the diamond on the timeline to move it.").clicked() {
                    ev.push(Event::KeyActivated(r));
                }
                let v = &mut k.view;
                changed |= ui.add(DragValue::new(&mut v.yaw).speed(0.5).fixed_decimals(1)).changed();
                changed |= ui.add(DragValue::new(&mut v.pitch).speed(0.5).range(-90.0..=90.0).fixed_decimals(1)).changed();
                changed |= ui.add(DragValue::new(&mut v.roll).speed(0.5).fixed_decimals(1)).changed();
                changed |= ui.add(DragValue::new(&mut v.fov).speed(0.5).range(5.0..=330.0).fixed_decimals(1)).changed();
                ui.add_enabled_ui(r + 1 < n, |ui| {
                    egui::ComboBox::from_id_salt(("ease", r)).selected_text(ease_label(k.ease)).show_ui(ui, |ui| {
                        for e in EASES {
                            changed |= ui.selectable_value(&mut k.ease, e, ease_label(e)).changed();
                        }
                    });
                });
                ui.add_enabled_ui(r + 1 < n && k.ease != Easing::Hold, |ui| {
                    egui::ComboBox::from_id_salt(("turn", r)).width(130.0).selected_text(turn_label(k.turn)).show_ui(ui, |ui| {
                        for t in Turn::ALL {
                            changed |= ui.selectable_value(&mut k.turn, t, turn_label(t)).changed();
                        }
                    })
                    .response
                    .on_hover_text(
                        "Which way the view turns to the next keyframe, seen from above. Clockwise turns right. \
                         If both keyframes face the same way, Clockwise or Anticlockwise makes a full 360° turn.",
                    );
                });
                ui.end_row();
            }
        });
        ui.horizontal(|ui| {
            if ui.button("Set keyframe (K)").on_hover_text("Store the current view at the playhead (updates an existing keyframe there)").clicked() {
                ev.push(Event::SetKeyframe);
            }
            if ui.add_enabled(n > 0, egui::Button::new("Delete keyframe")).clicked() {
                ev.push(Event::DeleteKeyframe);
            }
        });
        if changed {
            ev.push(Event::ClipChanged);
        }
        ev
    }
}
