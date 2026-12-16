//! Hardware decode backends and the decode command.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use ext360_core::insv::{InsvInfo, Layout};

use crate::{path_str, render_node, run_ok};

/// A decode (or encode) backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HwAccel {
    Cuda,
    Vaapi,
    Vulkan,
    /// CPU (software).
    None,
}

/// Hardware decode backends, in the order "auto" tries them.
pub const AUTO_ORDER: [HwAccel; 3] = [HwAccel::Cuda, HwAccel::Vaapi, HwAccel::Vulkan];

/// Backend choices as shown to the user: (name, label). "auto" is not an [`HwAccel`];
/// pass `None` as the preference to [`detect_hwaccel`] for it.
pub const HWACCELS: [(&str, &str); 5] = [
    ("auto", "Auto (best available)"),
    ("cuda", "NVIDIA CUDA (NVDEC)"),
    ("vaapi", "VA-API (AMD / Intel)"),
    ("vulkan", "Vulkan Video"),
    ("none", "CPU (software)"),
];

impl HwAccel {
    pub const ALL: [HwAccel; 4] = [HwAccel::Cuda, HwAccel::Vaapi, HwAccel::Vulkan, HwAccel::None];

    /// Name used by ffmpeg (`-hwaccel`), settings and the CLI.
    pub fn name(self) -> &'static str {
        match self {
            HwAccel::Cuda => "cuda",
            HwAccel::Vaapi => "vaapi",
            HwAccel::Vulkan => "vulkan",
            HwAccel::None => "none",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|h| h.name() == s)
    }

    /// Long label.
    pub fn label(self) -> &'static str {
        HWACCELS.iter().find(|(n, _)| *n == self.name()).map(|(_, l)| *l).unwrap_or("")
    }

    /// Short label for status displays.
    pub fn short_label(self) -> &'static str {
        match self {
            HwAccel::Cuda => "GPU (CUDA)",
            HwAccel::Vaapi => "GPU (VA-API)",
            HwAccel::Vulkan => "GPU (Vulkan)",
            HwAccel::None => "CPU",
        }
    }

    /// True for the GPU backends.
    pub fn is_gpu(self) -> bool {
        self != HwAccel::None
    }
}

impl std::fmt::Display for HwAccel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

pub(crate) fn cuda_device() -> String {
    std::env::var("EXT360_CUDA_DEVICE").unwrap_or_else(|_| "0".into())
}

pub(crate) fn vulkan_device() -> String {
    std::env::var("EXT360_VULKAN_DEVICE").unwrap_or_else(|_| "0".into())
}

fn dir_has_json(dir: &str) -> bool {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok()).any(|e| {
                let n = e.file_name();
                let n = n.to_string_lossy();
                n.ends_with(".json") && !n.starts_with('.')
            })
        })
        .unwrap_or(false)
}

fn env_nonempty(key: &str) -> bool {
    std::env::var_os(key).is_some_and(|v| !v.is_empty())
}

/// Cheap check that a backend could exist on this machine (before trying ffmpeg).
pub fn hwaccel_present(hw: HwAccel) -> bool {
    match hw {
        HwAccel::Cuda => Path::new("/dev/nvidiactl").exists(),
        HwAccel::Vaapi => render_node().is_some(),
        HwAccel::Vulkan => {
            dir_has_json("/usr/share/vulkan/icd.d")
                || dir_has_json("/etc/vulkan/icd.d")
                || env_nonempty("VK_ICD_FILENAMES")
                || env_nonempty("VK_DRIVER_FILES")
        }
        HwAccel::None => true,
    }
}

type HwKey = (HwAccel, String, u32, u32, &'static str); // layout by name: core's Layout is not Hash

fn hw_cache() -> &'static Mutex<HashMap<HwKey, bool>> {
    static CACHE: OnceLock<Mutex<HashMap<HwKey, bool>>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// The probe command [`hwaccel_works`] runs: decode two frames at quarter size.
pub fn hwaccel_test_command(info: &InsvInfo, hw: HwAccel) -> Vec<String> {
    let mut args: Vec<String> = ["ffmpeg", "-hide_banner", "-v", "error"].map(String::from).to_vec();
    args.extend(hw_input_args(hw));
    args.extend(["-i".into(), path_str(&info.path)]);
    args.extend(filter_args(info, info.lens_size / 4, hw));
    args.extend(["-frames:v", "2", "-f", "null", "-"].map(String::from));
    args
}

/// Whether this backend decodes this file's streams (tested once per codec/size).
pub fn hwaccel_works(info: &InsvInfo, hw: HwAccel) -> bool {
    if hw == HwAccel::None {
        return true;
    }
    let v = &info.video_streams[0];
    let key = (hw, v.codec.clone(), v.width, v.height, info.layout.name());
    if let Some(&ok) = hw_cache().lock().unwrap().get(&key) {
        return ok;
    }
    // Not holding the lock while ffmpeg runs; a concurrent duplicate probe is harmless.
    let ok = hwaccel_present(hw) && run_ok(&hwaccel_test_command(info, hw), Duration::from_secs(30));
    hw_cache().lock().unwrap().insert(key, ok);
    ok
}

/// Pick the decode backend: the preferred one if it works here, else the first that does.
///
/// `prefer: None` means "auto". The `EXT360_HWACCEL` environment variable
/// ("auto", "cuda", "vaapi", "vulkan" or "none") overrides `prefer`.
pub fn detect_hwaccel(info: &InsvInfo, prefer: Option<HwAccel>) -> HwAccel {
    let env = std::env::var("EXT360_HWACCEL").ok();
    detect_hwaccel_with(prefer, env.as_deref(), |hw| hwaccel_works(info, hw))
}

pub(crate) fn detect_hwaccel_with(
    prefer: Option<HwAccel>,
    env: Option<&str>,
    mut works: impl FnMut(HwAccel) -> bool,
) -> HwAccel {
    // Unknown names (including "auto") mean auto.
    let prefer = match env {
        Some(s) => HwAccel::from_name(s),
        None => prefer,
    };
    if prefer == Some(HwAccel::None) {
        return HwAccel::None;
    }
    let order = prefer.into_iter().chain(AUTO_ORDER.into_iter().filter(|h| Some(*h) != prefer));
    for hw in order {
        if works(hw) {
            return hw;
        }
    }
    HwAccel::None
}

/// `-init_hw_device ... -hwaccel ...` for a GPU decode backend (empty for software).
pub fn hw_input_args(hw: HwAccel) -> Vec<String> {
    // One named device shared by both lens decoders (the GPU filters need a common device).
    let dev = match hw {
        HwAccel::Vaapi => format!("vaapi=hw:{}", render_node().as_deref().unwrap_or("None")),
        HwAccel::Cuda => format!("cuda=hw:{}", cuda_device()),
        HwAccel::Vulkan => format!("vulkan=hw:{}", vulkan_device()),
        HwAccel::None => return vec![],
    };
    let hw = hw.name().to_string();
    vec![
        "-init_hw_device".into(),
        dev,
        "-hwaccel".into(),
        hw.clone(),
        "-hwaccel_device".into(),
        "hw".into(),
        "-hwaccel_output_format".into(),
        hw,
    ]
}

/// GPU scaler to `w`x`h` NV12.
pub fn gpu_scale(hw: HwAccel, w: u32, h: u32) -> String {
    // Always run the scaler, even at full size: it also converts 10-bit or
    // full-range variants to plain 8-bit NV12 on the GPU.
    match hw {
        HwAccel::Vaapi => format!("scale_vaapi=w={w}:h={h}:format=nv12"),
        HwAccel::Cuda => format!("scale_cuda=w={w}:h={h}:format=nv12:interp_algo=bilinear"),
        _ => format!("scale_vulkan=w={w}:h={h}:format=nv12"),
    }
}

/// `-filter_complex` producing one NV12 side-by-side frame on `[out]`.
pub fn filter_args(info: &InsvInfo, lens_px: u32, hw: HwAccel) -> Vec<String> {
    let s = lens_px;
    let full = s == info.lens_size;
    let dl = "hwdownload,format=nv12";
    let dual = info.layout == Layout::DualStream;
    if info.photo {
        // JPEG uses the BT.601 matrix; the renderer expects BT.709.
        let fc = format!(
            "[0:v:0]scale={}:{s}:flags=bilinear+accurate_rnd:in_color_matrix=bt601:out_color_matrix=bt709:in_range=pc:out_range=pc,format=nv12[out]",
            2 * s
        );
        return vec!["-filter_complex".into(), fc, "-map".into(), "[out]".into()];
    }
    let fc = if hw.is_gpu() {
        if !dual {
            format!("[0:v:0]{},{dl}[out]", gpu_scale(hw, 2 * s, s))
        } else if hw == HwAccel::Vaapi {
            // VA-API can place both lenses side by side on the GPU: one download per frame.
            let sc = gpu_scale(hw, s, s);
            format!("[0:v:0]{sc}[a];[0:v:1]{sc}[b];[a][b]hstack_vaapi=inputs=2,{dl}[out]")
        } else {
            // No GPU stacking filter for CUDA/Vulkan: download each lens and stack on the CPU.
            let sc = format!("{},{dl}", gpu_scale(hw, s, s));
            format!("[0:v:0]{sc}[a];[0:v:1]{sc}[b];[a][b]hstack=inputs=2[out]")
        }
    } else if dual {
        let sc = if full { String::new() } else { format!("scale={s}:{s}:flags=bilinear,") };
        format!("[0:v:0]{sc}format=nv12[a];[0:v:1]{sc}format=nv12[b];[a][b]hstack=inputs=2[out]")
    } else {
        let sc = if full { String::new() } else { format!("scale={}:{s}:flags=bilinear,", 2 * s) };
        format!("[0:v:0]{sc}format=nv12[out]")
    };
    vec!["-filter_complex".into(), fc, "-map".into(), "[out]".into()]
}

/// Number of CPUs, or 4 if unknown.
fn cpu_count() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

/// ffmpeg command writing NV12 side-by-side frames to stdout.
///
/// With `accurate == false` the seek lands on the preceding keyframe (fast, for scrubbing).
pub fn decode_command(
    info: &InsvInfo,
    start: f64,
    lens_px: u32,
    hw: HwAccel,
    frames: Option<u64>,
    accurate: bool,
) -> Vec<String> {
    let mut args: Vec<String> = ["ffmpeg", "-hide_banner", "-nostdin", "-v", "error"].map(String::from).to_vec();
    if hw.is_gpu() {
        args.extend(hw_input_args(hw));
    } else {
        args.extend(["-threads".into(), (cpu_count() / 2).max(2).to_string()]);
    }
    if start > 0.0 {
        args.extend(["-ss".into(), format!("{start:.6}")]);
        if !accurate {
            args.push("-noaccurate_seek".into());
        }
    }
    if info.photo {
        args.extend(["-f".into(), "jpeg_pipe".into()]);
    }
    args.extend(["-i".into(), path_str(&info.path)]);
    args.extend(filter_args(info, lens_px, hw));
    if let Some(n) = frames {
        args.extend(["-frames:v".into(), n.to_string()]);
    }
    // Passthrough: one output frame per decoded frame. The default (constant frame rate for
    // rawvideo) repeats the first frame when the seek lands between frames, which shifted
    // every later frame by one.
    args.extend(["-fps_mode", "passthrough", "-an", "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1"].map(String::from));
    args
}
