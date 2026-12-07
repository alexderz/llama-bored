//! Fast pure-CPU 2D vector + cached glyph rendering helpers on `tiny_skia::Pixmap`.

use std::collections::HashMap;

use fontdue::{Font, FontSettings, Metrics};
use llama_core::color::{Rgb, act_color};
use tiny_skia::{
    Color, FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Rect, Stroke, Transform,
};

/// Embedded fonts: Inter (from `kraken-lcd`) + DejaVu Sans Mono (bundled locally).
const INTER_SEMIBOLD: &[u8] = include_bytes!("../../kraken-lcd/assets/fonts/Inter-SemiBold.ttf");
const INTER_BOLD: &[u8] = include_bytes!("../../kraken-lcd/assets/fonts/Inter-Bold.ttf");
const INTER_EXTRABOLD: &[u8] = include_bytes!("../../kraken-lcd/assets/fonts/Inter-ExtraBold.ttf");
const MONO_REGULAR: &[u8] = include_bytes!("../assets/fonts/DejaVuSansMono.ttf");
const MONO_BOLD: &[u8] = include_bytes!("../assets/fonts/DejaVuSansMono-Bold.ttf");

/// Font face selector.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Face {
    SansSemi,
    SansBold,
    SansExtra,
    Mono,
    MonoBold,
}

struct CachedGlyph {
    metrics: Metrics,
    bitmap: Vec<u8>,
}

/// Persistent glyph cache so 1920x1080 text renders in a few milliseconds on CPU.
pub struct FontBank {
    sans_semi: Font,
    sans_bold: Font,
    sans_extra: Font,
    mono: Font,
    mono_bold: Font,
    cache: HashMap<(Face, u16, char), CachedGlyph>,
}

impl FontBank {
    #[must_use]
    pub fn load() -> Self {
        let settings = FontSettings::default();
        Self {
            sans_semi: Font::from_bytes(INTER_SEMIBOLD, settings).expect("Inter-SemiBold"),
            sans_bold: Font::from_bytes(INTER_BOLD, settings).expect("Inter-Bold"),
            sans_extra: Font::from_bytes(INTER_EXTRABOLD, settings).expect("Inter-ExtraBold"),
            mono: Font::from_bytes(MONO_REGULAR, settings).expect("DejaVuSansMono"),
            mono_bold: Font::from_bytes(MONO_BOLD, settings).expect("DejaVuSansMono-Bold"),
            cache: HashMap::with_capacity(1024),
        }
    }

    fn font(&self, face: Face) -> &Font {
        match face {
            Face::SansSemi => &self.sans_semi,
            Face::SansBold => &self.sans_bold,
            Face::SansExtra => &self.sans_extra,
            Face::Mono => &self.mono,
            Face::MonoBold => &self.mono_bold,
        }
    }

    fn glyph(&mut self, face: Face, px: f32, ch: char) -> &CachedGlyph {
        let key = (face, (px * 10.0).round() as u16, ch);
        if !self.cache.contains_key(&key) {
            let (metrics, bitmap) = self.font(face).rasterize(ch, px);
            self.cache.insert(key, CachedGlyph { metrics, bitmap });
        }
        &self.cache[&key]
    }

    /// Width of `text` in pixels at `px` size.
    pub fn measure(&mut self, face: Face, px: f32, text: &str) -> f32 {
        let mut w = 0.0f32;
        for ch in text.chars() {
            w += self.glyph(face, px, ch).metrics.advance_width;
        }
        w
    }

    /// Truncate `text` with `...` so its rendered width fits inside `max_w`.
    pub fn fit(&mut self, face: Face, px: f32, text: &str, max_w: f32) -> String {
        if self.measure(face, px, text) <= max_w {
            return text.to_owned();
        }
        let ell_w = self.measure(face, px, "…");
        let budget = (max_w - ell_w).max(0.0);
        let mut out = String::new();
        let mut acc = 0.0f32;
        for ch in text.chars() {
            let cw = self.glyph(face, px, ch).metrics.advance_width;
            if acc + cw > budget {
                break;
            }
            acc += cw;
            out.push(ch);
        }
        out.push('…');
        out
    }

    /// Draw left-aligned text with baseline at `baseline_y`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_text(
        &mut self,
        pixmap: &mut Pixmap,
        face: Face,
        px: f32,
        x: f32,
        baseline_y: f32,
        text: &str,
        color: Rgb,
    ) {
        let pw = pixmap.width() as i32;
        let ph = pixmap.height() as i32;
        let mut pen_x = x;
        for ch in text.chars() {
            let g = self.glyph(face, px, ch);
            let gw = g.metrics.width as i32;
            let gh = g.metrics.height as i32;
            let gx0 = (pen_x + g.metrics.xmin as f32).round() as i32;
            let gy0 = (baseline_y - g.metrics.ymin as f32 - gh as f32).round() as i32;
            let advance = g.metrics.advance_width;
            if gw > 0 && gh > 0 {
                let data = pixmap.data_mut();
                for row in 0..gh {
                    let dy = gy0 + row;
                    if dy < 0 || dy >= ph {
                        continue;
                    }
                    let src_row = (row * gw) as usize;
                    let dst_row = (dy * pw) as usize;
                    for col in 0..gw {
                        let dx = gx0 + col;
                        if dx < 0 || dx >= pw {
                            continue;
                        }
                        let alpha = g.bitmap[src_row + col as usize];
                        if alpha == 0 {
                            continue;
                        }
                        let idx = (dst_row + dx as usize) * 4;
                        if alpha == 255 {
                            data[idx] = color.r;
                            data[idx + 1] = color.g;
                            data[idx + 2] = color.b;
                            data[idx + 3] = 255;
                        } else {
                            let a = u16::from(alpha);
                            let inv = 255 - a;
                            data[idx] =
                                ((u16::from(color.r) * a + u16::from(data[idx]) * inv + 127) / 255)
                                    as u8;
                            data[idx + 1] =
                                ((u16::from(color.g) * a + u16::from(data[idx + 1]) * inv + 127)
                                    / 255) as u8;
                            data[idx + 2] =
                                ((u16::from(color.b) * a + u16::from(data[idx + 2]) * inv + 127)
                                    / 255) as u8;
                            data[idx + 3] = 255;
                        }
                    }
                }
            }
            pen_x += advance;
        }
    }

    /// Draw right-aligned text ending at `right_x`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_text_right(
        &mut self,
        pixmap: &mut Pixmap,
        face: Face,
        px: f32,
        right_x: f32,
        baseline_y: f32,
        text: &str,
        color: Rgb,
    ) {
        let w = self.measure(face, px, text);
        self.draw_text(pixmap, face, px, right_x - w, baseline_y, text, color);
    }

    /// Draw text truncated to `max_w`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_text_fit(
        &mut self,
        pixmap: &mut Pixmap,
        face: Face,
        px: f32,
        x: f32,
        baseline_y: f32,
        max_w: f32,
        text: &str,
        color: Rgb,
    ) {
        let fitted = self.fit(face, px, text, max_w);
        self.draw_text(pixmap, face, px, x, baseline_y, &fitted, color);
    }
}

/// Convert `Rgb` + alpha to `tiny_skia::Color`.
#[must_use]
pub fn sk_color(c: Rgb, alpha: u8) -> Color {
    Color::from_rgba8(c.r, c.g, c.b, alpha)
}

/// Exact Aura heated-bar stops matching `light.toml` (`#0000FF` -> `#FF0000` -> `#FF5000`).
#[must_use]
pub fn aura_color(pct: f32) -> Rgb {
    let p = pct.clamp(0.0, 125.0);
    if p <= 100.0 {
        let t = p / 100.0;
        Rgb {
            r: (255.0 * t).round() as u8,
            g: 0,
            b: (255.0 * (1.0 - t)).round() as u8,
        }
    } else {
        let t = (p - 100.0) / 25.0;
        Rgb {
            r: 255,
            g: (80.0 * t).round() as u8,
            b: 0,
        }
    }
}

/// Build a rounded-rectangle path.
fn rounded_rect_path(x: f32, y: f32, w: f32, h: f32, r: f32) -> Option<tiny_skia::Path> {
    let r = r.min(w * 0.5).min(h * 0.5).max(0.0);
    let mut pb = PathBuilder::new();
    if r <= 0.1 {
        let rect = Rect::from_xywh(x, y, w, h)?;
        pb.push_rect(rect);
        return pb.finish();
    }
    let k = 0.552_284_8 * r;
    pb.move_to(x + r, y);
    pb.line_to(x + w - r, y);
    pb.cubic_to(x + w - r + k, y, x + w, y + r - k, x + w, y + r);
    pb.line_to(x + w, y + h - r);
    pb.cubic_to(x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h);
    pb.line_to(x + r, y + h);
    pb.cubic_to(x + r - k, y + h, x, y + h - r + k, x, y + h - r);
    pb.line_to(x, y + r);
    pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
    pb.close();
    pb.finish()
}

/// Fill a rounded rectangle.
#[allow(clippy::too_many_arguments)]
pub fn fill_rrect(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    color: Rgb,
    alpha: u8,
) {
    let Some(path) = rounded_rect_path(x, y, w, h, r) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(sk_color(color, alpha));
    paint.anti_alias = true;
    pixmap.fill_path(
        &path,
        &paint,
        FillRule::Winding,
        Transform::identity(),
        None,
    );
}

/// Stroke a rounded rectangle.
#[allow(clippy::too_many_arguments)]
pub fn stroke_rrect(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    width: f32,
    color: Rgb,
    alpha: u8,
) {
    let Some(path) = rounded_rect_path(x, y, w, h, r) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(sk_color(color, alpha));
    paint.anti_alias = true;
    let stroke = Stroke {
        width,
        ..Stroke::default()
    };
    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

/// Fill a sharp axis-aligned rectangle.
pub fn fill_rect(pixmap: &mut Pixmap, x: f32, y: f32, w: f32, h: f32, color: Rgb, alpha: u8) {
    let Some(rect) = Rect::from_xywh(x, y, w, h) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(sk_color(color, alpha));
    paint.anti_alias = false;
    pixmap.fill_rect(rect, &paint, Transform::identity(), None);
}

/// Draw a horizontal divider line.
pub fn hline(pixmap: &mut Pixmap, x: f32, y: f32, w: f32, color: Rgb) {
    fill_rect(pixmap, x, y, w, 1.0, color, 255);
}

/// Draw a filled circle (status dot / model pip).
pub fn fill_circle(pixmap: &mut Pixmap, cx: f32, cy: f32, r: f32, color: Rgb) {
    let Some(path) = PathBuilder::from_circle(cx, cy, r) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(sk_color(color, 255));
    paint.anti_alias = true;
    pixmap.fill_path(
        &path,
        &paint,
        FillRule::Winding,
        Transform::identity(),
        None,
    );
}

/// Draw a segmented gauge bar with plasma or solid coloring.
#[allow(clippy::too_many_arguments)]
pub fn draw_seg_bar(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    value: f32,
    max_val: f32,
    segs: usize,
    solid: Option<Rgb>,
    use_aura: bool,
) {
    if segs == 0 || w <= 0.0 || h <= 0.0 {
        return;
    }
    let gap = 2.5f32;
    let seg_w = ((w - gap * (segs.saturating_sub(1) as f32)) / segs as f32).max(2.0);
    let frac = if max_val > 0.0 && value.is_finite() {
        (value / max_val).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let filled = (frac * segs as f32).round() as usize;
    let empty_col = Rgb {
        r: 0x17,
        g: 0x1E,
        b: 0x2F,
    };
    for i in 0..segs {
        let sx = x + i as f32 * (seg_w + gap);
        let col = if i < filled {
            if let Some(c) = solid {
                c
            } else {
                let pos = ((i as f32 + 0.5) / segs as f32) * max_val;
                if use_aura {
                    aura_color(pos)
                } else {
                    act_color(pos)
                }
            }
        } else {
            empty_col
        };
        fill_rrect(pixmap, sx, y, seg_w, h, 1.5, col, 255);
    }
}

/// Draw a proportional 3-segment context bar (`cached | new | out`).
#[allow(clippy::too_many_arguments)]
pub fn draw_ctx_bar(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    cached_pct: f32,
    new_pct: f32,
    out_pct: f32,
    live: bool,
) {
    let track = Rgb {
        r: 0x15,
        g: 0x1C,
        b: 0x2C,
    };
    fill_rrect(pixmap, x, y, w, h, 2.5, track, 255);
    let c_w = (w * (cached_pct.clamp(0.0, 100.0) / 100.0)).min(w);
    let n_w = (w * (new_pct.clamp(0.0, 100.0) / 100.0)).min((w - c_w).max(0.0));
    let o_w = (w * (out_pct.clamp(0.0, 100.0) / 100.0)).min((w - c_w - n_w).max(0.0));

    if c_w >= 1.0 {
        fill_rect(
            pixmap,
            x,
            y,
            c_w,
            h,
            Rgb {
                r: 0x26,
                g: 0x48,
                b: 0xF0,
            },
            255,
        );
    }
    if n_w >= 1.0 {
        fill_rect(
            pixmap,
            x + c_w,
            y,
            n_w,
            h,
            Rgb {
                r: 0x38,
                g: 0xBD,
                b: 0xF8,
            },
            255,
        );
    }
    if o_w >= 1.0 {
        fill_rect(
            pixmap,
            x + c_w + n_w,
            y,
            o_w,
            h,
            Rgb {
                r: 0xFF,
                g: 0xD0,
                b: 0x50,
            },
            255,
        );
    }
    if live {
        let head_x = (x + c_w + n_w + o_w).min(x + w - 4.0);
        fill_rect(
            pixmap,
            head_x,
            y,
            4.0,
            h,
            Rgb {
                r: 0xFF,
                g: 0x2A,
                b: 0x14,
            },
            255,
        );
    }
}

/// Stroke an anti-aliased polyline.
pub fn stroke_polyline(pixmap: &mut Pixmap, points: &[(f32, f32)], width: f32, color: Rgb) {
    if points.len() < 2 {
        return;
    }
    let mut pb = PathBuilder::new();
    pb.move_to(points[0].0, points[0].1);
    for &(px, py) in &points[1..] {
        pb.line_to(px, py);
    }
    let Some(path) = pb.finish() else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(sk_color(color, 255));
    paint.anti_alias = true;
    let stroke = Stroke {
        width,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };
    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

/// Draw a pill badge with rounded border, translucent fill, and centered text.
#[allow(clippy::too_many_arguments)]
pub fn draw_pill(
    pixmap: &mut Pixmap,
    fonts: &mut FontBank,
    x: f32,
    y: f32,
    h: f32,
    px: f32,
    text: &str,
    fg: Rgb,
    bg: Rgb,
    bg_alpha: u8,
    border: Rgb,
) -> f32 {
    let tw = fonts.measure(Face::MonoBold, px, text);
    let w = tw + 16.0;
    fill_rrect(pixmap, x, y, w, h, 4.0, bg, bg_alpha);
    stroke_rrect(pixmap, x, y, w, h, 4.0, 1.0, border, 220);
    let baseline = y + (h + px * 0.72) * 0.5;
    fonts.draw_text(pixmap, Face::MonoBold, px, x + 8.0, baseline, text, fg);
    w
}
