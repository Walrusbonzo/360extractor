//! Small persistent preferences (~/.config/ext360/settings.json).

use std::path::PathBuf;

use ext360_core::gyro::{StabMode, StabSettings};

use ext360_core::project::ExportSettings;

use crate::ui::{ExportScope, VideoExportSettings};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub preview_px: u32,
    pub hwaccel: String,
    pub muted: bool,
    pub last_dir: Option<PathBuf>,
    /// Used for newly opened videos: the last choice made in the editor.
    pub stab: StabSettings,
    /// The export panel's last choices, folder included, used for every video opened.
    pub export: ExportSettings,
    pub export_scope: ExportScope,
    /// Width of 360° clip exports.
    pub equirect_width: u32,
    /// The full-video export dialog's last choices.
    pub video_export: VideoExportSettings,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            preview_px: 1920,
            hwaccel: "auto".into(),
            muted: false,
            last_dir: None,
            stab: StabSettings { mode: StabMode::Smooth, horizon: true, rolling_shutter: true, ..Default::default() },
            export: ExportSettings::default(),
            export_scope: ExportScope::All,
            equirect_width: 5760,
            video_export: VideoExportSettings::default(),
        }
    }
}

fn path() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?;
    Some(base.join("ext360").join("settings.json"))
}

impl Settings {
    pub fn load() -> Self {
        path()
            .and_then(|p| std::fs::read(p).ok())
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        if let Some(p) = path() {
            if let Some(d) = p.parent() {
                let _ = std::fs::create_dir_all(d);
            }
            if let Ok(s) = serde_json::to_string_pretty(self) {
                let _ = std::fs::write(p, s);
            }
        }
    }
}
