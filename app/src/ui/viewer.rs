//! Interactive 360° viewer: drag to look around, wheel to zoom, shift/right-drag to roll.
//!
//! Frames are reprojected by the Vulkan renderer (ext360-gpu) into RGBA and shown
//! as an egui texture.

use std::sync::Arc;

use egui::{pos2, vec2, Align2, Color32, ColorImage, FontId, Pos2, Rect, Sense, Stroke, TextureHandle, TextureOptions, Ui};
use ext360_core::gyro::Stabilizer;
use ext360_core::insv::InsvInfo;
use ext360_core::project::View;
use ext360_core::{Mat3, PixFmt, Projection};
use ext360_gpu::Renderer;

use ext360_core::mat::{mul, mul_vec, IDENTITY};

pub struct Viewer {
    pub renderer: Option<Renderer>,
    pub render_error: String,
    has_source: bool,
    has_frame: bool,
    lens_px: u32,
    pub view: View,
    pub projection: Projection,
    pub aspect: f64,
    pub overview: bool,
    pub level: Mat3,
    /// Replaces `level` when stabilisation is on.
    pub stab: Option<Arc<Stabilizer>>,
    /// Index of the frame on screen.
    frame_index: u64,
    pub hud_lines: Vec<String>,
    pub badge: String,
    drag: Option<(Pos2, View, bool)>,
    frame_serial: u64,
    image_key: Option<(Vec<u64>, u64)>,
    texture: Option<TextureHandle>,
}

impl Default for Viewer {
    fn default() -> Self {
        Viewer {
            renderer: None,
            render_error: String::new(),
            has_source: false,
            has_frame: false,
            lens_px: 0,
            view: View::default(),
            projection: Projection::Rectilinear,
            aspect: 16.0 / 9.0,
            overview: false,
            level: IDENTITY,
            stab: None,
            frame_index: 0,
            hud_lines: vec![],
            badge: String::new(),
            drag: None,
            frame_serial: 0,
            image_key: None,
            texture: None,
        }
    }
}

impl Viewer {
    fn ensure_renderer(&mut self) -> bool {
        if self.renderer.is_none() && self.render_error.is_empty() {
            match Renderer::new() {
                Ok(r) => self.renderer = Some(r),
                Err(e) => {
                    self.render_error =
                        format!("Vulkan is needed for the preview but isn't usable here ({e:#}). Install your GPU's Vulkan driver.")
                }
            }
        }
        self.renderer.is_some()
    }

    /// Prepare for a new file. Returns an error message to show, if any.
    pub fn set_source(&mut self, info: &InsvInfo) -> Option<String> {
        self.has_source = true;
        self.has_frame = false;
        self.image_key = None;
        if !self.ensure_renderer() {
            return Some(self.render_error.clone());
        }
        let lens = crate::render::lens_setup(info);
        self.renderer.as_mut().unwrap().configure(info.full_range, lens);
        None
    }

    #[cfg(test)]
    pub fn has_frame(&self) -> bool {
        self.has_frame
    }

    pub fn device_name(&self) -> Option<String> {
        self.renderer.as_ref().map(|r| r.device_name().to_string())
    }

    pub fn show_frame(&mut self, frame: crate::decode::Decoded) {
        if let Some(r) = self.renderer.as_mut() {
            let lens_px = match &frame {
                crate::decode::Decoded::Cpu(f) => f.lens_px,
                crate::decode::Decoded::Gpu(f) => f.lens_px,
            };
            let index = frame.index();
            if let Err(e) = frame.upload(r) {
                self.render_error = format!("{e:#}");
                return;
            }
            self.lens_px = lens_px;
            self.frame_index = index;
            self.has_frame = true;
            self.frame_serial += 1;
        }
    }

    pub fn set_view(&mut self, view: View, projection: Projection) {
        self.view = view;
        self.projection = projection;
    }

    /// Letterboxed picture inside `avail` matching the output aspect.
    fn frame_rect(&self, avail: Rect) -> Rect {
        let aspect = if self.overview || self.projection == Projection::Equirect { 2.0 } else { self.aspect as f32 };
        let (w, h) = if avail.width() / avail.height().max(1.0) > aspect {
            (avail.height() * aspect, avail.height())
        } else {
            (avail.width(), avail.width() / aspect)
        };
        Rect::from_center_size(avail.center(), vec2(w.max(1.0), h.max(1.0)))
    }

    fn update_texture(&mut self, ui: &Ui, w: u32, h: u32) {
        if !self.has_frame {
            return;
        }
        let v = &self.view;
        let base = self.stab.as_ref().map_or(self.level, |s| s.base(self.frame_index));
        let rolling = self.stab.as_ref().map_or([0.0; 3], |s| s.rolling(self.frame_index));
        let mut key: Vec<u64> = base.iter().flatten().chain(&rolling).map(|x| x.to_bits()).collect();
        key.extend([w as u64, h as u64, self.overview as u64]);
        if !self.overview {
            key.extend([v.yaw, v.pitch, v.roll, v.fov].map(f64::to_bits));
            key.push(self.projection as u64);
        }
        let key = (key, self.frame_serial);
        if self.image_key.as_ref() == Some(&key) && self.texture.is_some() {
            return;
        }
        let r = self.renderer.as_mut().unwrap();
        r.set_rolling_shutter(rolling);
        let res = if self.overview {
            r.render(&base, 360.0, Projection::Equirect, w, h, PixFmt::Rgba, Some(1))
        } else {
            let n = ext360_gpu::supersampling(self.projection, v.fov, w, self.lens_px).min(2);
            r.render(&mul(&base, &v.matrix()), v.fov, self.projection, w, h, PixFmt::Rgba, Some(n))
        };
        match res {
            Ok(buf) => {
                let img = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], buf);
                match &mut self.texture {
                    Some(t) => t.set(img, TextureOptions::LINEAR),
                    None => self.texture = Some(ui.ctx().load_texture("viewer", img, TextureOptions::LINEAR)),
                }
                self.image_key = Some(key);
            }
            Err(e) => self.render_error = format!("{e:#}"),
        }
    }

    /// Draw the viewer; returns the edited view when the user dragged, zoomed or aimed.
    pub fn ui(&mut self, ui: &mut Ui) -> Option<View> {
        let (avail, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        let ppp = ui.ctx().pixels_per_point();
        let fr = self.frame_rect(avail);
        // Physical pixels; widths a multiple of 4 keep every output format happy.
        let pw = ((fr.width() * ppp) as u32 / 4 * 4).max(4);
        let ph = ((fr.height() * ppp) as u32 / 2 * 2).max(2);
        self.update_texture(ui, pw, ph);
        let edited = self.interact(ui, &resp, fr);

        let p = ui.painter_at(avail);
        p.rect_filled(avail, 0.0, Color32::from_rgb(18, 18, 20));
        if self.has_frame {
            if let Some(t) = &self.texture {
                p.image(t.id(), fr, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
            }
        }
        self.paint_hud(&p, avail, fr);
        edited
    }

    fn paint_hud(&self, p: &egui::Painter, avail: Rect, fr: Rect) {
        if self.overview && self.has_frame {
            // Mark where the current view is pointing.
            let d = mul_vec(&self.view.matrix(), &[0.0, 0.0, 1.0]);
            let lon = d[0].atan2(d[2]);
            let lat = d[1].clamp(-1.0, 1.0).asin();
            let c = pos2(
                fr.left() + ((lon / std::f64::consts::PI * 0.5 + 0.5) as f32) * fr.width(),
                fr.top() + ((0.5 - lat / std::f64::consts::PI) as f32) * fr.height(),
            );
            let s = Stroke::new(2.0_f32, Color32::from_rgb(255, 80, 60));
            p.circle_stroke(c, 9.0, s);
            p.line_segment([c - vec2(15.0, 0.0), c + vec2(15.0, 0.0)], s);
            p.line_segment([c - vec2(0.0, 15.0), c + vec2(0.0, 15.0)], s);
        }
        let font = FontId::proportional(13.0);
        if !self.hud_lines.is_empty() {
            let galleys: Vec<_> =
                self.hud_lines.iter().map(|s| p.layout_no_wrap(s.clone(), font.clone(), Color32::from_gray(235))).collect();
            let lh = galleys[0].size().y;
            let bw = galleys.iter().map(|g| g.size().x).fold(0.0, f32::max) + 16.0;
            let bh = lh * galleys.len() as f32 + 10.0;
            p.rect_filled(Rect::from_min_size(fr.min + vec2(8.0, 8.0), vec2(bw, bh)), 0.0, Color32::from_black_alpha(140));
            for (i, g) in galleys.into_iter().enumerate() {
                p.galley(fr.min + vec2(16.0, 13.0 + i as f32 * lh), g, Color32::from_gray(235));
            }
        }
        if !self.badge.is_empty() {
            let g = p.layout_no_wrap(self.badge.clone(), font.clone(), Color32::WHITE);
            let bw = g.size().x + 16.0;
            let r = Rect::from_min_size(pos2(fr.right() - bw - 8.0, fr.top() + 8.0), vec2(bw, g.size().y + 8.0));
            p.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(200, 120, 0, 200));
            p.galley(r.min + vec2(8.0, 4.0), g, Color32::WHITE);
        }
        if !self.has_frame {
            let msg = if !self.has_source {
                "Open an Insta360 .insv file (File ▸ Open, or drag it here)".to_string()
            } else if !self.render_error.is_empty() {
                self.render_error.clone()
            } else {
                "Loading…".to_string()
            };
            let g = p.layout(msg, FontId::proportional(14.0), Color32::from_gray(150), avail.width() - 40.0);
            p.galley(avail.center() - g.size() / 2.0, g, Color32::from_gray(150));
        } else if !self.render_error.is_empty() {
            p.text(fr.left_bottom() + vec2(8.0, -8.0), Align2::LEFT_BOTTOM, &self.render_error, font, Color32::LIGHT_RED);
        }
    }

    /// Body-frame direction under a screen position (None outside the picture).
    fn direction_at(&self, fr: Rect, pos: Pos2) -> Option<[f64; 3]> {
        let u = ((pos.x - fr.left()) / fr.width() * 2.0 - 1.0) as f64;
        let v = (1.0 - (pos.y - fr.top()) / fr.height() * 2.0) as f64;
        if u.abs() > 1.0 || v.abs() > 1.0 {
            return None;
        }
        use std::f64::consts::PI;
        if self.overview || self.projection == Projection::Equirect {
            let (lon, lat) = (u * PI, v * PI / 2.0);
            let d = [lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos()];
            return Some(if self.overview { d } else { mul_vec(&self.view.matrix(), &d) });
        }
        let aspect = (fr.width() / fr.height()) as f64;
        let fov = self.view.fov.to_radians();
        let d = if self.projection == Projection::Stereographic {
            let k = 2.0 * (fov / 4.0).tan();
            let q = [u * k, v * k / aspect];
            let r = q[0].hypot(q[1]);
            let th = 2.0 * (r / 2.0).atan();
            if r > 1e-9 {
                [th.sin() * q[0] / r, th.sin() * q[1] / r, th.cos()]
            } else {
                [0.0, 0.0, 1.0]
            }
        } else {
            let t = (fov / 2.0).tan();
            let d = [u * t, v * t / aspect, 1.0];
            let n = (d[0] * d[0] + d[1] * d[1] + 1.0).sqrt();
            [d[0] / n, d[1] / n, 1.0 / n]
        };
        Some(mul_vec(&self.view.matrix(), &d))
    }

    fn aim_at(&mut self, d: [f64; 3]) {
        self.view.yaw = d[0].atan2(d[2]).to_degrees();
        self.view.pitch = d[1].clamp(-1.0, 1.0).asin().to_degrees();
    }

    fn interact(&mut self, ui: &Ui, resp: &egui::Response, fr: Rect) -> Option<View> {
        let mut edited = false;
        let (pos, primary_pressed, secondary_pressed, down, shift, scroll) = ui.input(|i| {
            (
                i.pointer.interact_pos(),
                i.pointer.primary_pressed(),
                i.pointer.secondary_pressed(),
                i.pointer.any_down(),
                i.modifiers.shift,
                i.smooth_scroll_delta.y,
            )
        });
        if resp.hovered() && (primary_pressed || secondary_pressed) {
            if let Some(p) = pos {
                if self.overview && primary_pressed {
                    if let Some(d) = self.direction_at(fr, p) {
                        self.aim_at(d);
                        edited = true;
                    }
                } else {
                    self.drag = Some((p, self.view, secondary_pressed || shift));
                }
            }
        }
        if !down {
            self.drag = None;
        }
        if let (Some((start, v0, roll)), Some(p)) = (self.drag, pos) {
            if !self.overview && p != start {
                let (dx, dy) = ((p.x - start.x) as f64, (p.y - start.y) as f64);
                if roll {
                    self.view.roll = v0.roll + dx * 0.25;
                } else {
                    let span = if self.projection == Projection::Equirect { 180.0 } else { v0.fov };
                    let dpp = (span / (fr.width() as f64).max(1.0)).min(0.5);
                    self.view.yaw = v0.yaw - dx * dpp;
                    self.view.pitch = (v0.pitch + dy * dpp).clamp(-90.0, 90.0);
                }
                edited = true;
            }
        }
        if resp.double_clicked() && !self.overview {
            if let Some(d) = pos.and_then(|p| self.direction_at(fr, p)) {
                self.aim_at(d);
                edited = true;
            }
        }
        if resp.hovered() && scroll != 0.0 && !self.overview && self.projection != Projection::Equirect {
            let steps = (scroll / 50.0) as f64;
            let (lo, hi) = self.projection.fov_limits();
            self.view.fov = (self.view.fov * 0.92f64.powf(steps)).clamp(lo, hi);
            edited = true;
        }
        edited.then_some(self.view)
    }
}
