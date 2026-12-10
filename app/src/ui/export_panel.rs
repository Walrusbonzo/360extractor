//! Clip export options and the Export button, pinned to the bottom of the side panel.

use std::path::{Path, PathBuf};

use egui::{RichText, Ui};
use ext360_core::project::{ExportSettings, Project};
use ext360_core::Projection;
use ext360_media::HwAccel;
use serde::{Deserialize, Serialize};

use crate::settings::Settings;

use super::export_dialog::{EncoderBox, EQUI_WIDTHS, SIZE_PRESETS};

/// Width of the drop-down lists.
const COMBO_WIDTH: f32 = 250.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    All,
    Selected,
}

pub struct ExportPanel {
    pub scope: Scope,
    size: usize,
    cw: u32,
    ch: u32,
    equi: usize,
    enc: EncoderBox,
    dir: String,
    join: bool,
    full: bool,
    pub error: String,
}

/// What the user did in the panel this frame.
#[derive(Default)]
pub struct PanelEvents {
    /// A choice changed (see [`ExportPanel::store`]).
    pub changed: bool,
    pub export: bool,
}

impl ExportPanel {
    /// The last choices from `settings` (the folder falls back to the project's, then the video's).
    pub fn new(settings: &Settings, project: &Project, hw: HwAccel) -> Self {
        let s = &settings.export;
        let size = SIZE_PRESETS.iter().position(|&(_, w, h)| (w, h) == (s.width, s.height)).unwrap_or(SIZE_PRESETS.len() - 1);
        let dir = [&s.out_dir, &project.export.out_dir]
            .into_iter()
            .find(|d| !d.is_empty())
            .cloned()
            .unwrap_or_else(|| default_dir(&project.source));
        ExportPanel {
            scope: settings.export_scope,
            size,
            cw: s.width,
            ch: s.height,
            equi: EQUI_WIDTHS.iter().position(|e| e.1 == settings.equirect_width).unwrap_or(1),
            enc: EncoderBox::new(s, hw),
            dir,
            join: s.join,
            full: s.full_res_decode,
            error: String::new(),
        }
    }

    pub fn equirect_width(&self) -> u32 {
        EQUI_WIDTHS[self.equi].1
    }

    fn frame_size(&self) -> (u32, u32) {
        match SIZE_PRESETS[self.size] {
            (_, 0, 0) => (self.cw & !1, self.ch & !1),
            (_, w, h) => (w, h),
        }
    }

    /// Remember the choices for every video, and store them in the project's export settings.
    pub fn store(&self, settings: &mut Settings, project: &mut ExportSettings) {
        self.apply(project);
        self.apply(&mut settings.export);
        settings.export_scope = self.scope;
        settings.equirect_width = self.equirect_width();
    }

    fn apply(&self, s: &mut ExportSettings) {
        let (w, h) = self.frame_size();
        s.width = w;
        s.height = h;
        s.encoder = self.enc.encoder.clone();
        s.quality = self.enc.quality;
        s.prores_profile = self.enc.prores_profile.clone();
        s.audio = self.enc.audio;
        s.out_dir = self.dir.clone();
        s.join = self.join;
        s.full_res_decode = self.full;
    }

    /// Ids of the clips to export, in project order.
    pub fn clip_ids(&self, project: &Project, selected_id: Option<&str>) -> Vec<String> {
        project
            .clips
            .iter()
            .filter(|c| self.scope == Scope::All || Some(c.id.as_str()) == selected_id)
            .map(|c| c.id.clone())
            .collect()
    }

    /// Why the export can't start, if it can't.
    pub fn validate(&self, project: &Project, ids: &[String]) -> Option<String> {
        if ids.is_empty() {
            return Some(match self.scope {
                Scope::All => "Add a clip first.".into(),
                Scope::Selected => "Select a clip first.".into(),
            });
        }
        if self.dir.trim().is_empty() {
            return Some("Choose an export folder.".into());
        }
        let clips: Vec<_> = ids.iter().filter_map(|id| project.clip_by_id(id)).collect();
        let (w, h) = self.frame_size();
        if clips.iter().any(|c| c.projection != Projection::Equirect) {
            if let Some(e) = self.enc.size_error(w, h) {
                return Some(e);
            }
        }
        if clips.iter().any(|c| c.projection == Projection::Equirect) {
            let ew = self.equirect_width();
            if let Some(e) = self.enc.size_error(ew, ew / 2) {
                return Some(e);
            }
        }
        None
    }

    pub fn ui(&mut self, ui: &mut Ui, enabled: bool) -> PanelEvents {
        let before = (self.snapshot(), self.scope, self.equi);
        let mut export = false;
        ui.add_space(4.0);
        ui.heading("Export");
        ui.add_enabled_ui(enabled, |ui| {
            egui::Grid::new("export_opts").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label("Clips");
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.scope, Scope::All, "All clips");
                    ui.selectable_value(&mut self.scope, Scope::Selected, "Selected clip");
                });
                ui.end_row();
                ui.label("Frame size");
                egui::ComboBox::from_id_salt("size").width(COMBO_WIDTH).selected_text(SIZE_PRESETS[self.size].0).show_ui(ui, |ui| {
                    for (i, p) in SIZE_PRESETS.iter().enumerate() {
                        ui.selectable_value(&mut self.size, i, p.0);
                    }
                });
                ui.end_row();
                if SIZE_PRESETS[self.size].1 == 0 {
                    ui.label("Custom size");
                    ui.horizontal(|ui| {
                        ui.add(egui::DragValue::new(&mut self.cw).range(64..=8192));
                        ui.label("×");
                        ui.add(egui::DragValue::new(&mut self.ch).range(64..=8192));
                    });
                    ui.end_row();
                }
                ui.label("360° clips");
                egui::ComboBox::from_id_salt("equi").width(COMBO_WIDTH).selected_text(EQUI_WIDTHS[self.equi].0).show_ui(ui, |ui| {
                    for (i, p) in EQUI_WIDTHS.iter().enumerate() {
                        ui.selectable_value(&mut self.equi, i, p.0);
                    }
                });
                ui.end_row();
                self.enc.ui(ui, COMBO_WIDTH);
                ui.label("Folder");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.dir).desired_width(COMBO_WIDTH - 70.0));
                    if ui.button("Browse…").clicked() {
                        if let Some(d) = rfd::FileDialog::new().set_title("Export folder").set_directory(&self.dir).pick_folder() {
                            self.dir = d.to_string_lossy().into_owned();
                        }
                    }
                });
                ui.end_row();
            });
            ui.checkbox(&mut self.join, "Also join the clips into one video (no re-encode)");
            ui.checkbox(&mut self.full, "Decode at full resolution (best quality; slower)");
            if !self.error.is_empty() {
                ui.colored_label(egui::Color32::LIGHT_RED, &self.error);
            }
            let row = egui::vec2(ui.available_width(), ui.spacing().interact_size.y);
            ui.allocate_ui_with_layout(row, egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let label = match self.scope {
                    Scope::All => "Export clips (Ctrl+E)",
                    Scope::Selected => "Export clip (Ctrl+E)",
                };
                export = ui.button(RichText::new(label).strong()).clicked();
            });
        });
        ui.add_space(4.0);
        let changed = before != (self.snapshot(), self.scope, self.equi);
        if changed {
            self.error.clear();
        }
        PanelEvents { changed, export }
    }

    /// The project settings this panel controls, to spot changes.
    fn snapshot(&self) -> ExportSettings {
        let mut s = ExportSettings::default();
        self.apply(&mut s);
        s
    }
}

fn default_dir(source: &str) -> String {
    let src_dir = Path::new(source).parent().map(Path::to_path_buf).unwrap_or_else(|| {
        std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/"))
    });
    let clips = src_dir.join("clips");
    (if clips.is_dir() { clips } else { src_dir }).to_string_lossy().into_owned()
}
