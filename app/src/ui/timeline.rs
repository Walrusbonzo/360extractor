//! Timeline: ruler, playhead, in/out marks, clips and the selected clip's keyframes.

use egui::{pos2, vec2, Align2, Color32, CursorIcon, FontId, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Ui};
use ext360_core::project::{Clip, Easing};
use ext360_core::Projection;

const RULER_H: f32 = 24.0;
const CLIP_Y: f32 = RULER_H + 6.0;
const CLIP_H: f32 = 34.0;
const KEY_Y: f32 = CLIP_Y + CLIP_H + 6.0;
const KEY_H: f32 = 16.0;
const EDGE_PX: f32 = 6.0;
pub const HEIGHT: f32 = KEY_Y + KEY_H + 10.0;

const CLIP_COLORS: [Color32; 6] = [
    Color32::from_rgb(70, 130, 220),
    Color32::from_rgb(70, 170, 120),
    Color32::from_rgb(200, 140, 60),
    Color32::from_rgb(170, 90, 190),
    Color32::from_rgb(60, 160, 170),
    Color32::from_rgb(200, 90, 90),
];

pub fn fmt_time(t: f64, frac: bool) -> String {
    let t = t.max(0.0);
    let h = (t / 3600.0).floor();
    let m = ((t - h * 3600.0) / 60.0).floor();
    let s = t - h * 3600.0 - m * 60.0;
    match (frac, h > 0.0) {
        (true, true) => format!("{}:{:02}:{:06.3}", h as u64, m as u64, s),
        (true, false) => format!("{}:{:06.3}", m as u64, s),
        (false, true) => format!("{}:{:02}:{:02}", h as u64, m as u64, s as u64),
        (false, false) => format!("{}:{:02}", m as u64, s as u64),
    }
}

pub enum Event {
    /// time, final (false while scrubbing)
    Seek(f64, bool),
    SelectClip(String),
    /// A clip's start/end was dragged.
    ClipEdited,
    /// clip id, keyframe index, new time
    KeyMoved(String, usize, f64),
    KeyClicked(usize),
}

#[derive(Clone)]
enum Drag {
    Seek,
    Start(String),
    End(String),
    Key(String, usize),
}

enum Hit {
    Key(String, usize),
    Start(String),
    End(String),
    Clip(String),
    Seek,
}

pub struct Timeline {
    pub duration: f64,
    pub fps: f64,
    pub v0: f64,
    pub v1: f64,
    drag: Option<Drag>,
    last_playhead: f64,
}

impl Default for Timeline {
    fn default() -> Self {
        Timeline { duration: 0.0, fps: 30.0, v0: 0.0, v1: 1.0, drag: None, last_playhead: 0.0 }
    }
}

pub struct State<'a> {
    pub clips: &'a mut Vec<Clip>,
    pub selected_id: Option<&'a str>,
    pub selected_key: Option<usize>,
    pub playhead: f64,
    pub mark_in: Option<f64>,
    pub mark_out: Option<f64>,
}

impl Timeline {
    pub fn set_source(&mut self, duration: f64, fps: f64) {
        self.duration = duration.max(1e-3);
        self.fps = fps;
        self.v0 = 0.0;
        self.v1 = self.duration;
        self.drag = None;
    }

    pub fn zoom_fit(&mut self) {
        self.v0 = 0.0;
        self.v1 = self.duration;
    }

    fn x_of(&self, r: Rect, t: f64) -> f32 {
        r.left() + ((t - self.v0) / (self.v1 - self.v0).max(1e-9) * r.width() as f64) as f32
    }

    fn t_of(&self, r: Rect, x: f32) -> f64 {
        let t = self.v0 + ((x - r.left()) / r.width().max(1.0)) as f64 * (self.v1 - self.v0);
        t.clamp(0.0, self.duration)
    }

    fn hit(&self, r: Rect, st: &State, p: Pos2) -> Hit {
        let (x, y) = (p.x, p.y - r.top());
        let sel = st.selected_id.and_then(|id| st.clips.iter().find(|c| c.id == id));
        if let Some(sel) = sel {
            if (KEY_Y - 2.0..=KEY_Y + KEY_H + 2.0).contains(&y) {
                for (i, k) in sel.keyframes.iter().enumerate() {
                    if (self.x_of(r, k.t) - x).abs() <= 7.0 {
                        return Hit::Key(sel.id.clone(), i);
                    }
                }
            }
        }
        if (CLIP_Y..=CLIP_Y + CLIP_H).contains(&y) {
            // Prefer the selected clip's edges, then any clip.
            let ordered = sel.into_iter().chain(st.clips.iter().filter(|c| Some(c.id.as_str()) != st.selected_id));
            for c in ordered {
                if (x - self.x_of(r, c.start)).abs() <= EDGE_PX {
                    return Hit::Start(c.id.clone());
                }
                if (x - self.x_of(r, c.end)).abs() <= EDGE_PX {
                    return Hit::End(c.id.clone());
                }
            }
            for c in st.clips.iter().rev() {
                if self.x_of(r, c.start) <= x && x <= self.x_of(r, c.end) {
                    return Hit::Clip(c.id.clone());
                }
            }
        }
        Hit::Seek
    }

    pub fn ui(&mut self, ui: &mut Ui, mut st: State) -> Vec<Event> {
        let mut ev = Vec::new();
        let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), HEIGHT), Sense::click_and_drag());
        if self.duration <= 0.0 {
            ui.painter().rect_filled(rect, 0.0, ui.visuals().extreme_bg_color);
            return ev;
        }
        // Keep the playhead visible when zoomed in (only when it moved, so manual scrolling sticks).
        if st.playhead != self.last_playhead {
            self.last_playhead = st.playhead;
            let span = self.v1 - self.v0;
            if st.playhead < self.v0 || st.playhead > self.v1 {
                self.v0 = (st.playhead - span * 0.1).min(self.duration - span).max(0.0);
                self.v1 = self.v0 + span;
            }
        }
        self.handle_input(ui, rect, &resp, &mut st, &mut ev);
        self.paint(ui, rect, &st);
        ev
    }

    fn handle_input(&mut self, ui: &Ui, rect: Rect, resp: &egui::Response, st: &mut State, ev: &mut Vec<Event>) {
        let (pressed, down, pos, scroll, ctrl) = ui.input(|i| {
            (i.pointer.primary_pressed(), i.pointer.primary_down(), i.pointer.interact_pos(), i.raw_scroll_delta, i.modifiers.ctrl)
        });
        let snap = |v: f64, fps: f64| (v * fps).round() / fps;
        if resp.double_clicked() {
            if let Some(p) = pos {
                if p.y - rect.top() < RULER_H {
                    self.zoom_fit();
                }
            }
        }
        if pressed && resp.hovered() {
            if let Some(p) = pos {
                let t = self.t_of(rect, p.x);
                self.drag = Some(match self.hit(rect, st, p) {
                    Hit::Key(id, i) => {
                        ev.push(Event::KeyClicked(i));
                        Drag::Key(id, i)
                    }
                    Hit::Start(id) => {
                        if Some(id.as_str()) != st.selected_id {
                            ev.push(Event::SelectClip(id.clone()));
                        }
                        Drag::Start(id)
                    }
                    Hit::End(id) => {
                        if Some(id.as_str()) != st.selected_id {
                            ev.push(Event::SelectClip(id.clone()));
                        }
                        Drag::End(id)
                    }
                    Hit::Clip(id) => {
                        if Some(id.as_str()) != st.selected_id {
                            ev.push(Event::SelectClip(id));
                        }
                        ev.push(Event::Seek(t, false));
                        Drag::Seek
                    }
                    Hit::Seek => {
                        ev.push(Event::Seek(t, false));
                        Drag::Seek
                    }
                });
            }
        } else if let (Some(drag), Some(p)) = (self.drag.clone(), pos) {
            let t = self.t_of(rect, p.x);
            if !down {
                if let Drag::Seek = drag {
                    ev.push(Event::Seek(t, true));
                }
                self.drag = None;
            } else if resp.dragged() || resp.is_pointer_button_down_on() {
                let fps = self.fps;
                match drag {
                    Drag::Seek => ev.push(Event::Seek(t, false)),
                    Drag::Start(id) => {
                        if let Some(c) = st.clips.iter_mut().find(|c| c.id == id) {
                            c.start = snap(t.min(c.end - 1.0 / fps), fps);
                            c.clamp_keyframes();
                            ev.push(Event::ClipEdited);
                        }
                    }
                    Drag::End(id) => {
                        if let Some(c) = st.clips.iter_mut().find(|c| c.id == id) {
                            c.end = snap(t.max(c.start + 1.0 / fps), fps);
                            c.clamp_keyframes();
                            ev.push(Event::ClipEdited);
                        }
                    }
                    Drag::Key(id, idx) => {
                        if let Some(c) = st.clips.iter().find(|c| c.id == id) {
                            let nt = snap(t.clamp(c.start, c.end), fps);
                            ev.push(Event::KeyMoved(id, idx, nt));
                        }
                    }
                }
            }
        }
        // Hover cursor.
        if self.drag.is_none() {
            if let Some(p) = resp.hover_pos() {
                match self.hit(rect, st, p) {
                    Hit::Start(_) | Hit::End(_) => ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal),
                    Hit::Key(..) => ui.ctx().set_cursor_icon(CursorIcon::PointingHand),
                    _ => {}
                }
            }
        }
        // Wheel: scroll; Ctrl+wheel: zoom around the cursor.
        if resp.hovered() && scroll != egui::Vec2::ZERO {
            let delta = (scroll.y / 50.0) as f64;
            let span = self.v1 - self.v0;
            if ctrl {
                if let Some(p) = pos {
                    let tc = self.t_of(rect, p.x);
                    let span = (span * 0.8f64.powf(delta)).clamp((20.0 / self.fps).min(self.duration), self.duration);
                    let frac = ((p.x - rect.left()) / rect.width().max(1.0)) as f64;
                    self.v0 = (tc - frac * span).max(0.0).min(self.duration - span);
                    self.v1 = self.v0 + span;
                }
            } else {
                let shift = -delta * span * 0.1 + (scroll.x / 50.0) as f64 * span * 0.1;
                self.v0 = (self.v0 + shift).max(0.0).min(self.duration - span);
                self.v1 = self.v0 + span;
            }
        }
    }

    fn paint(&self, ui: &Ui, rect: Rect, st: &State) {
        let p = ui.painter_at(rect);
        let vis = ui.visuals();
        let text_col = vis.text_color();
        p.rect_filled(rect, 0.0, vis.extreme_bg_color);
        p.rect_filled(Rect::from_min_size(rect.min, vec2(rect.width(), RULER_H)), 0.0, vis.faint_bg_color);
        let top = rect.top();
        let w = rect.width() as f64;
        // Ruler ticks: a step giving ~90 px between labels.
        let span = self.v1 - self.v0;
        let steps = [1.0 / self.fps, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 900.0, 1800.0, 3600.0];
        let step = steps.iter().copied().find(|s| s / span * w >= 90.0).unwrap_or(3600.0);
        let font = FontId::proportional(11.0);
        let mut t = (self.v0 / step).floor() * step;
        let stroke = Stroke::new(1.0_f32, text_col);
        while t <= self.v1 + step {
            let x = self.x_of(rect, t);
            p.line_segment([pos2(x, top + RULER_H - 8.0), pos2(x, top + RULER_H)], stroke);
            p.text(pos2(x + 3.0, top + RULER_H - 9.0), Align2::LEFT_BOTTOM, fmt_time(t, step < 1.0), font.clone(), text_col);
            for j in 1..5 {
                let xm = self.x_of(rect, t + step * j as f64 / 5.0);
                p.line_segment([pos2(xm, top + RULER_H - 3.0), pos2(xm, top + RULER_H)], stroke);
            }
            t += step;
        }
        // In/out marks.
        if st.mark_in.is_some() || st.mark_out.is_some() {
            let a = st.mark_in.unwrap_or(0.0);
            let b = st.mark_out.unwrap_or(self.duration);
            if b > a {
                p.rect_filled(
                    Rect::from_x_y_ranges(self.x_of(rect, a)..=self.x_of(rect, b), top + RULER_H..=rect.bottom()),
                    0.0,
                    Color32::from_rgba_unmultiplied(255, 210, 0, 40),
                );
            }
            for m in [st.mark_in, st.mark_out].into_iter().flatten() {
                let x = self.x_of(rect, m);
                p.line_segment([pos2(x, top + RULER_H), pos2(x, rect.bottom())], Stroke::new(2.0_f32, Color32::from_rgb(240, 190, 0)));
            }
        }
        // Clips.
        for (i, c) in st.clips.iter().enumerate() {
            let (xs, xe) = (self.x_of(rect, c.start), self.x_of(rect, c.end));
            if xe < rect.left() || xs > rect.right() {
                continue;
            }
            let selected = Some(c.id.as_str()) == st.selected_id;
            let col = CLIP_COLORS[i % CLIP_COLORS.len()];
            let col = if selected { col } else { col.gamma_multiply(0.75).to_opaque() };
            let r = Rect::from_min_size(pos2(xs, top + CLIP_Y), vec2((xe - xs).max(2.0), CLIP_H));
            p.rect_filled(r, 4.0, col);
            if selected {
                p.rect_stroke(r, 4.0, Stroke::new(2.0_f32, Color32::WHITE), StrokeKind::Inside);
            }
            let label = format!("{}{}", c.name, if c.projection == Projection::Equirect { "  · 360°" } else { "" });
            let clip_p = p.with_clip_rect(r.shrink2(vec2(4.0, 0.0)).intersect(rect));
            clip_p.text(pos2(xs + 6.0, r.center().y), Align2::LEFT_CENTER, label, FontId::proportional(13.0), Color32::WHITE);
            for k in &c.keyframes {
                let xk = self.x_of(rect, k.t);
                p.line_segment(
                    [pos2(xk, r.bottom() - 6.0), pos2(xk, r.bottom())],
                    Stroke::new(1.0_f32, Color32::from_white_alpha(150)),
                );
            }
        }
        // Keyframes of the selected clip, with transition segments between them.
        if let Some(sel) = st.selected_id.and_then(|id| st.clips.iter().find(|c| c.id == id)) {
            let cy = top + KEY_Y + KEY_H / 2.0;
            let orange = Color32::from_rgb(255, 170, 60);
            for w in sel.keyframes.windows(2) {
                let (a, b) = (self.x_of(rect, w[0].t), self.x_of(rect, w[1].t));
                let stroke = Stroke::new(2.0_f32, orange);
                if w[0].ease == Easing::Hold {
                    p.extend(Shape::dashed_line(&[pos2(a, cy), pos2(b, cy)], stroke, 6.0, 4.0));
                } else {
                    p.line_segment([pos2(a, cy), pos2(b, cy)], stroke);
                }
            }
            for (i, k) in sel.keyframes.iter().enumerate() {
                let xk = self.x_of(rect, k.t);
                let fill = if Some(i) == st.selected_key { Color32::from_rgb(255, 230, 120) } else { orange };
                p.add(Shape::convex_polygon(
                    vec![pos2(xk, cy - 7.0), pos2(xk + 7.0, cy), pos2(xk, cy + 7.0), pos2(xk - 7.0, cy)],
                    fill,
                    Stroke::new(1.0_f32, Color32::from_rgb(40, 20, 0)),
                ));
            }
        }
        // Playhead.
        let xp = self.x_of(rect, st.playhead);
        let red = Color32::from_rgb(230, 50, 50);
        p.line_segment([pos2(xp, top), pos2(xp, rect.bottom())], Stroke::new(2.0_f32, red));
        p.add(Shape::convex_polygon(vec![pos2(xp - 6.0, top), pos2(xp + 6.0, top), pos2(xp, top + 8.0)], red, Stroke::NONE));
    }
}
