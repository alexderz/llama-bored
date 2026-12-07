//! 1920x1080 pure-CPU telemetry dashboard layout (`tiny-skia` + `fontdue`).
//!
//! Five primary zones plus footer, matching the approved v0.9 Telemetry Engine design:
//! - Zone 1 (y 12..60):   Top Command Strip + Thermal Aura bar
//! - Zone 2 (y 70..286):  Three Hero Pillars — SPEED · EFFORT · YIELD
//! - Zone 3 (y 296..608): Multi-Model Kinetic Activity Lanes (left) + Per-GPU Hardware Deck & Host (right)
//! - Zone 4 (y 618..792): Synchronized Dual-Track Timeline (WRITE ↑, READ ↓, Thermal Strain curve, Yield strip)
//! - Zone 5 (y 802..1030): Content-Free Recent Requests & Yield Ledger
//! - Zone 6 (y 1038..1068): Health & LED Feed Footer

use llama_core::color::{Rgb, act_color, hex};
use llama_core::dash::{DashLane, DashState};
use llama_core::wire::{GpuWire, WireSnapshot};
use tiny_skia::{Color, Pixmap};

use crate::canvas::{
    Face, FontBank, aura_color, draw_ctx_bar, draw_pill, draw_seg_bar, fill_circle, fill_rect,
    fill_rrect, hline, stroke_polyline, stroke_rrect,
};

pub const WIDTH: u32 = 1920;
pub const HEIGHT: u32 = 1080;

const BG_PAGE: Rgb = hex(0x05060B);
const BG_CARD: Rgb = hex(0x0A0D16);
const BG_SUB: Rgb = hex(0x0E1220);
const BG_DARK: Rgb = hex(0x070A12);
const BORDER: Rgb = hex(0x1C2438);
const BORDER_SUB: Rgb = hex(0x1A2236);
const DIVIDER: Rgb = hex(0x161D2E);
const TEXT_HI: Rgb = hex(0xFFFFFF);
const TEXT_MAIN: Rgb = hex(0xDCE4F5);
const TEXT_MUTED: Rgb = hex(0x8B97B3);
const TEXT_DIM: Rgb = hex(0x63708E);
const CYAN: Rgb = hex(0x50C8F0);
const SKY: Rgb = hex(0x38BDF8);
const GREEN: Rgb = hex(0x30D158);
const GREEN_HI: Rgb = hex(0x7CF08C);
const AMBER: Rgb = hex(0xFFB030);
const GOLD: Rgb = hex(0xFFD050);
const CRIMSON: Rgb = hex(0xF21E5A);
const RED: Rgb = hex(0xFF2A14);
const MAGENTA: Rgb = hex(0xC21CC8);
const ORANGE: Rgb = hex(0xFF5A12);

const LANE_COLORS: [Rgb; 6] = [CRIMSON, SKY, MAGENTA, AMBER, GREEN, hex(0x7A1FE8)];

/// Render one complete 1920x1080 frame into `pixmap`.
pub fn render_frame(
    pixmap: &mut Pixmap,
    fonts: &mut FontBank,
    snap: Option<&WireSnapshot>,
    dash: Option<&DashState>,
    led_feed_label: &str,
) {
    pixmap.fill(Color::from_rgba8(BG_PAGE.r, BG_PAGE.g, BG_PAGE.b, 255));

    let pad = 14.0f32;
    let full_w = WIDTH as f32 - pad * 2.0; // 1892 px

    draw_top_bar(pixmap, fonts, pad, 12.0, full_w, 48.0, snap, dash);
    draw_pillars(
        pixmap,
        fonts,
        pad,
        70.0,
        full_w,
        216.0,
        snap,
        dash,
        led_feed_label,
    );
    draw_middle(pixmap, fonts, pad, 296.0, full_w, 312.0, snap, dash);
    draw_timeline(pixmap, fonts, pad, 618.0, full_w, 174.0, dash);
    draw_recent(pixmap, fonts, pad, 802.0, full_w, 228.0, dash);
    draw_footer(pixmap, fonts, pad, 1038.0, full_w, 30.0, snap, dash);
}

#[allow(clippy::too_many_arguments)]
fn draw_card_shell(
    pixmap: &mut Pixmap,
    fonts: &mut FontBank,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    title: &str,
    right_note: &str,
    right_color: Rgb,
) {
    fill_rrect(pixmap, x, y, w, h, 8.0, BG_CARD, 255);
    stroke_rrect(pixmap, x, y, w, h, 8.0, 1.2, BORDER, 255);
    fonts.draw_text(
        pixmap,
        Face::SansBold,
        14.0,
        x + 14.0,
        y + 22.0,
        title,
        TEXT_MAIN,
    );
    if !right_note.is_empty() {
        fonts.draw_text_right(
            pixmap,
            Face::Mono,
            13.0,
            x + w - 14.0,
            y + 22.0,
            right_note,
            right_color,
        );
    }
    hline(pixmap, x + 12.0, y + 31.0, w - 24.0, DIVIDER);
}

#[allow(clippy::too_many_arguments)]
fn draw_top_bar(
    pixmap: &mut Pixmap,
    fonts: &mut FontBank,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    snap: Option<&WireSnapshot>,
    dash: Option<&DashState>,
) {
    fill_rrect(pixmap, x, y, w, h, 8.0, hex(0x0B0E17), 255);
    stroke_rrect(pixmap, x, y, w, h, 8.0, 1.2, BORDER, 255);

    let host = dash
        .map(|d| d.host_name.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("LLAMA-NODE");
    let mut cx = x + 16.0;
    let base_y = y + 30.0;
    fonts.draw_text(pixmap, Face::SansExtra, 18.0, cx, base_y, host, TEXT_HI);
    cx += fonts.measure(Face::SansExtra, 18.0, host) + 14.0;

    let ver = "llama-bored 0.9";
    fonts.draw_text(pixmap, Face::Mono, 13.5, cx, base_y - 1.0, ver, TEXT_DIM);
    cx += fonts.measure(Face::Mono, 13.5, ver) + 16.0;

    let state =
        dash.map(|d| d.state.as_str())
            .unwrap_or(if snap.is_some() { "ready" } else { "no_data" });
    let (pill_text, fg, bg, alpha, bd) = match state {
        "full_house" => ("● FULL HOUSE", hex(0x000000), GOLD, 255, GOLD),
        "crunching" | "streaming" => ("● CRUNCHING", TEXT_HI, CRIMSON, 80, CRIMSON),
        "starting" => ("● LOADING", hex(0x000000), AMBER, 255, AMBER),
        "ai_down" => ("● AI DOWN", hex(0x000000), AMBER, 255, AMBER),
        "no_data" => ("● NO DATA", TEXT_HI, RED, 110, RED),
        _ => ("● READY", GREEN_HI, GREEN, 45, GREEN),
    };
    let pw = draw_pill(
        pixmap,
        fonts,
        cx,
        y + 10.0,
        28.0,
        13.5,
        pill_text,
        fg,
        bg,
        alpha,
        bd,
    );
    cx += pw + 18.0;

    let n_models = snap.map(|s| s.ai.models.len()).unwrap_or(0);
    let n_gpus = snap
        .map(|s| s.gpus.len().max(usize::from(s.host.gpu_c.is_some())))
        .unwrap_or(0);
    let model_word = if n_models == 1 { "MODEL" } else { "MODELS" };
    let summary = format!("{n_models} {model_word} · {n_gpus} GPUs");
    fonts.draw_text(
        pixmap,
        Face::MonoBold,
        14.0,
        cx,
        base_y - 1.0,
        &summary,
        TEXT_MAIN,
    );
    cx += fonts.measure(Face::MonoBold, 14.0, &summary) + 16.0;

    if let Some(d) = dash {
        let streams = format!("{} RUN · {} Q", d.speed.running, d.speed.queued);
        fonts.draw_text(
            pixmap,
            Face::MonoBold,
            14.0,
            cx,
            base_y - 1.0,
            &streams,
            SKY,
        );
    }

    // Center: Heat bar (matches physical Aura LED strip stops!)
    let thermal_pct = snap.and_then(|s| s.host.thermal_pct).unwrap_or(0.0);
    let thermal_src = snap
        .and_then(|s| s.host.thermal_source.as_deref())
        .unwrap_or("--");
    let bar_x = x + w * 0.43 + 114.0;
    fonts.draw_text_right(
        pixmap,
        Face::MonoBold,
        13.0,
        bar_x - 14.0,
        base_y - 1.0,
        "HEAT",
        TEXT_MUTED,
    );
    draw_seg_bar(
        pixmap,
        bar_x,
        y + 17.0,
        180.0,
        14.0,
        thermal_pct,
        125.0,
        22,
        None,
        true,
    );
    let pct_lbl = format!("{thermal_pct:.0}%");
    fonts.draw_text(
        pixmap,
        Face::MonoBold,
        14.0,
        bar_x + 190.0,
        base_y - 1.0,
        &pct_lbl,
        heat_readout_color(thermal_pct),
    );
    let pct_w = fonts.measure(Face::MonoBold, 14.0, &pct_lbl);
    let src_lbl = format!(" · {thermal_src}");
    fonts.draw_text(
        pixmap,
        Face::MonoBold,
        14.0,
        bar_x + 190.0 + pct_w,
        base_y - 1.0,
        &src_lbl,
        TEXT_MAIN,
    );

    // Right: Coolant + Uptime + Clock
    let mut rx = x + w - 16.0;
    let uptime = dash
        .map(|d| format_uptime(d.uptime_s))
        .unwrap_or_else(|| "--".into());
    let up_str = format!("up {uptime}");
    fonts.draw_text_right(
        pixmap,
        Face::Mono,
        13.5,
        rx,
        base_y - 1.0,
        &up_str,
        TEXT_MUTED,
    );
    rx -= fonts.measure(Face::Mono, 13.5, &up_str) + 18.0;

    let clock = dash
        .map(|d| d.clock.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| snap.map(|s| format_wall_hms(s.t_wall_ms)))
        .unwrap_or_else(|| "--:--:--".into());
    fonts.draw_text_right(
        pixmap,
        Face::MonoBold,
        15.0,
        rx,
        base_y - 1.0,
        &clock,
        TEXT_HI,
    );
    rx -= fonts.measure(Face::MonoBold, 15.0, &clock) + 20.0;

    if let Some(cool) = snap.and_then(|s| s.host.coolant_c) {
        let cs = format!("COOL {cool:.1}°C");
        fonts.draw_text_right(pixmap, Face::MonoBold, 14.0, rx, base_y - 1.0, &cs, CYAN);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_pillars(
    pixmap: &mut Pixmap,
    fonts: &mut FontBank,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    snap: Option<&WireSnapshot>,
    dash: Option<&DashState>,
    led_feed_label: &str,
) {
    let gap = 10.0;
    let cw = (w - gap * 2.0) / 3.0;
    draw_speed_card(pixmap, fonts, x, y, cw, h, dash);
    draw_effort_card(pixmap, fonts, x + cw + gap, y, cw, h, snap, led_feed_label);
    draw_yield_card(pixmap, fonts, x + (cw + gap) * 2.0, y, cw, h, snap, dash);
}

fn draw_speed_card(
    pixmap: &mut Pixmap,
    fonts: &mut FontBank,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    dash: Option<&DashState>,
) {
    draw_card_shell(pixmap, fonts, x, y, w, h, "SPEED", "", TEXT_DIM);
    let inner_x = x + 14.0;
    let half_w = (w - 42.0) / 2.0;

    let (w_tps, w_src, w_ceil, r_tps, r_src, r_ceil) = match dash {
        Some(d) => (
            d.speed.write_tps,
            d.speed.write_src.as_str(),
            d.speed.write_ceiling.max(10.0),
            d.speed.read_tps,
            d.speed.read_src.as_str(),
            d.speed.read_ceiling.max(100.0),
        ),
        None => (None, "--", 250.0, None, "--", 1500.0),
    };

    // WRITE column
    fonts.draw_text(
        pixmap,
        Face::MonoBold,
        12.5,
        inner_x,
        y + 52.0,
        "WRITE",
        TEXT_MUTED,
    );
    fonts.draw_text_right(
        pixmap,
        Face::Mono,
        12.0,
        inner_x + half_w,
        y + 52.0,
        w_src,
        SKY,
    );
    let w_val = w_tps.map(format_tps).unwrap_or_else(|| "0".into());
    let w_col = w_tps
        .filter(|v| *v > 0.5)
        .map(|v| act_color((v / w_ceil) * 112.0))
        .unwrap_or(TEXT_DIM);
    fonts.draw_text(
        pixmap,
        Face::SansExtra,
        48.0,
        inner_x,
        y + 104.0,
        &w_val,
        w_col,
    );
    let w_num_w = fonts.measure(Face::SansExtra, 48.0, &w_val);
    fonts.draw_text(
        pixmap,
        Face::Mono,
        14.0,
        inner_x + w_num_w + 6.0,
        y + 104.0,
        "tok/s",
        TEXT_MUTED,
    );
    draw_seg_bar(
        pixmap,
        inner_x,
        y + 116.0,
        half_w,
        10.0,
        w_tps.unwrap_or(0.0),
        w_ceil,
        18,
        None,
        false,
    );

    // READ column
    let rx = inner_x + half_w + 14.0;
    fonts.draw_text(
        pixmap,
        Face::MonoBold,
        12.5,
        rx,
        y + 52.0,
        "READ",
        TEXT_MUTED,
    );
    fonts.draw_text_right(pixmap, Face::Mono, 12.0, rx + half_w, y + 52.0, r_src, CYAN);
    let r_val = r_tps.map(format_tps).unwrap_or_else(|| "0".into());
    let r_col = if r_tps.is_some_and(|v| v > 0.5) {
        CYAN
    } else {
        TEXT_DIM
    };
    fonts.draw_text(pixmap, Face::SansExtra, 48.0, rx, y + 104.0, &r_val, r_col);
    let r_num_w = fonts.measure(Face::SansExtra, 48.0, &r_val);
    fonts.draw_text(
        pixmap,
        Face::Mono,
        14.0,
        rx + r_num_w + 6.0,
        y + 104.0,
        "tok/s",
        TEXT_MUTED,
    );
    draw_seg_bar(
        pixmap,
        rx,
        y + 116.0,
        half_w,
        10.0,
        r_tps.unwrap_or(0.0),
        r_ceil,
        18,
        Some(SKY),
        false,
    );

    // Sub-meta lines
    if let Some(d) = dash {
        let conc = if d.speed.running >= 2 {
            let each = w_tps.map(|t| t / d.speed.running as f32).unwrap_or(0.0);
            format!("{} active · ~{each:.0} t/s", d.speed.running)
        } else if d.speed.running == 1 {
            format!("1 active · {w_val} t/s")
        } else {
            "0 active".into()
        };
        fonts.draw_text_fit(
            pixmap,
            Face::Mono,
            13.5,
            inner_x,
            y + 154.0,
            w * 0.52,
            &conc,
            TEXT_MAIN,
        );

        let lat = format!(
            "TTFT {} · ITL {}",
            d.speed
                .ttft_ms
                .map(|v| format!("{v:.0}ms"))
                .unwrap_or_else(|| "--".into()),
            d.speed
                .itl_p50_ms
                .map(|v| format!("{v:.1}ms"))
                .unwrap_or_else(|| "--".into()),
        );
        fonts.draw_text_right(
            pixmap,
            Face::Mono,
            13.5,
            x + w - 14.0,
            y + 154.0,
            &lat,
            TEXT_MUTED,
        );

        if !d.speed.spec_summary.is_empty() {
            fonts.draw_text_fit(
                pixmap,
                Face::Mono,
                13.0,
                inner_x,
                y + 186.0,
                w * 0.56,
                &d.speed.spec_summary,
                GREEN_HI,
            );
        }
        if let Some(ctx_v) = d.speed.ctx_scanned_tps {
            let cs = format!("Scan {}/s", compact_num(ctx_v as u64));
            fonts.draw_text_right(
                pixmap,
                Face::Mono,
                13.0,
                x + w - 14.0,
                y + 186.0,
                &cs,
                TEXT_MUTED,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_effort_card(
    pixmap: &mut Pixmap,
    fonts: &mut FontBank,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    snap: Option<&WireSnapshot>,
    led_feed_label: &str,
) {
    let badge = format!("LED: {led_feed_label}");
    draw_card_shell(pixmap, fonts, x, y, w, h, "EFFORT", &badge, ORANGE);

    let inner_x = x + 14.0;
    let box_w = (w - 38.0) / 2.0;
    let box_y = y + 40.0;
    let box_h = 84.0;

    // Thermal Strain box
    fill_rrect(pixmap, inner_x, box_y, box_w, box_h, 6.0, BG_SUB, 255);
    stroke_rrect(
        pixmap, inner_x, box_y, box_w, box_h, 6.0, 1.0, BORDER_SUB, 255,
    );
    let t_pct = snap.and_then(|s| s.host.thermal_pct).unwrap_or(0.0);
    let t_src = snap
        .and_then(|s| s.host.thermal_source.as_deref())
        .unwrap_or("--");
    fonts.draw_text(
        pixmap,
        Face::MonoBold,
        12.0,
        inner_x + 10.0,
        box_y + 18.0,
        "THERMAL",
        TEXT_MUTED,
    );
    fonts.draw_text_right(
        pixmap,
        Face::MonoBold,
        12.0,
        inner_x + box_w - 10.0,
        box_y + 18.0,
        t_src,
        GOLD,
    );
    fonts.draw_text(
        pixmap,
        Face::SansExtra,
        34.0,
        inner_x + 10.0,
        box_y + 56.0,
        &format!("{t_pct:.0}%"),
        act_color(t_pct),
    );
    draw_seg_bar(
        pixmap,
        inner_x + 10.0,
        box_y + 66.0,
        box_w - 20.0,
        9.0,
        t_pct,
        125.0,
        16,
        None,
        true,
    );

    // Compute Effort box
    let bx2 = inner_x + box_w + 10.0;
    fill_rrect(pixmap, bx2, box_y, box_w, box_h, 6.0, BG_SUB, 255);
    stroke_rrect(pixmap, bx2, box_y, box_w, box_h, 6.0, 1.0, BORDER_SUB, 255);
    let e_pct = snap.and_then(|s| s.host.effort_pct).unwrap_or(0.0);
    let e_src = snap
        .and_then(|s| s.host.effort_source.as_deref())
        .unwrap_or("--");
    fonts.draw_text(
        pixmap,
        Face::MonoBold,
        12.0,
        bx2 + 10.0,
        box_y + 18.0,
        "LOAD",
        TEXT_MUTED,
    );
    fonts.draw_text_right(
        pixmap,
        Face::MonoBold,
        12.0,
        bx2 + box_w - 10.0,
        box_y + 18.0,
        e_src,
        CRIMSON,
    );
    fonts.draw_text(
        pixmap,
        Face::SansExtra,
        34.0,
        bx2 + 10.0,
        box_y + 56.0,
        &format!("{e_pct:.0}%"),
        act_color(e_pct),
    );
    draw_seg_bar(
        pixmap,
        bx2 + 10.0,
        box_y + 66.0,
        box_w - 20.0,
        9.0,
        e_pct,
        100.0,
        16,
        None,
        false,
    );

    // Power breakdown line
    let pwr_y = y + 148.0;
    fonts.draw_text(
        pixmap,
        Face::MonoBold,
        13.0,
        inner_x,
        pwr_y,
        "POWER",
        TEXT_MUTED,
    );
    if let Some(s) = snap {
        let mut p_text = match (s.host.gpu_w, s.host.gpu_limit_w) {
            (Some(w), Some(lim)) => format!("{w:.0} / {lim:.0} W"),
            (Some(w), None) => format!("{w:.0} W"),
            _ => "-- W".into(),
        };
        let mut parts = Vec::new();
        for g in &s.gpus {
            if let Some(gw) = g.gpu_w {
                let lbl = if g.label.is_empty() {
                    format!("G{}", g.index)
                } else {
                    g.label.clone()
                };
                parts.push(format!("{lbl} {gw:.0}W"));
            }
        }
        if let Some(cw) = s.host.cpu_w {
            parts.push(format!("CPU {cw:.0}W"));
        }
        if !parts.is_empty() {
            p_text.push_str(&format!("  ({})", parts.join(" · ")));
        }
        fonts.draw_text_right(
            pixmap,
            Face::Mono,
            13.0,
            x + w - 14.0,
            pwr_y,
            &p_text,
            TEXT_MAIN,
        );
    }

    hline(pixmap, inner_x, y + 158.0, w - 28.0, DIVIDER);

    // Thermal sensor chips row (up to 6 sensors cleanly spaced)
    if let Some(s) = snap {
        let chips = collect_temp_chips(s);
        let mut tx = inner_x;
        let ty = y + 184.0;
        for (lbl, c, strain) in chips.iter().take(6) {
            let col = if *strain >= 100.0 {
                RED
            } else if *strain >= 75.0 {
                AMBER
            } else if *strain >= 50.0 {
                MAGENTA
            } else {
                SKY
            };
            fonts.draw_text(pixmap, Face::Mono, 12.5, tx, ty, lbl, TEXT_MUTED);
            tx += fonts.measure(Face::Mono, 12.5, lbl) + 4.0;
            let deg = format!("{c:.0}°");
            fonts.draw_text(pixmap, Face::MonoBold, 13.0, tx, ty, &deg, col);
            tx += fonts.measure(Face::MonoBold, 13.0, &deg) + 14.0;
            if tx > x + w - 70.0 {
                break;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_yield_card(
    pixmap: &mut Pixmap,
    fonts: &mut FontBank,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    snap: Option<&WireSnapshot>,
    dash: Option<&DashState>,
) {
    draw_card_shell(pixmap, fonts, x, y, w, h, "YIELD", "", TEXT_DIM);

    let inner_x = x + 14.0;
    let box_w = (w - 38.0) / 2.0;
    let box_y = y + 40.0;
    let box_h = 84.0;

    // OUT / JOULE box
    fill_rrect(pixmap, inner_x, box_y, box_w, box_h, 6.0, BG_SUB, 255);
    stroke_rrect(
        pixmap, inner_x, box_y, box_w, box_h, 6.0, 1.0, BORDER_SUB, 255,
    );
    let tj = dash.and_then(|d| d.yield_stats.out_tok_per_j);
    let wh_m = dash
        .and_then(|d| d.yield_stats.wh_per_m_out)
        .map(|v| format!("{v:.0} Wh/1M"))
        .unwrap_or_else(|| "-- Wh/1M".into());
    fonts.draw_text(
        pixmap,
        Face::MonoBold,
        12.0,
        inner_x + 10.0,
        box_y + 18.0,
        "TOK / J",
        TEXT_MUTED,
    );
    fonts.draw_text_right(
        pixmap,
        Face::Mono,
        12.0,
        inner_x + box_w - 10.0,
        box_y + 18.0,
        &wh_m,
        GREEN_HI,
    );
    let tj_str = tj
        .map(|v| format!("{v:.2}"))
        .unwrap_or_else(|| "0.00".into());
    let tj_col = match tj {
        Some(v) if v >= 1.2 => GREEN,
        Some(v) if v >= 0.5 => AMBER,
        _ => TEXT_DIM,
    };
    fonts.draw_text(
        pixmap,
        Face::SansExtra,
        34.0,
        inner_x + 10.0,
        box_y + 56.0,
        &tj_str,
        tj_col,
    );
    let tjw = fonts.measure(Face::SansExtra, 34.0, &tj_str);
    fonts.draw_text(
        pixmap,
        Face::Mono,
        13.0,
        inner_x + 14.0 + tjw,
        box_y + 56.0,
        "t/J",
        TEXT_MUTED,
    );
    draw_seg_bar(
        pixmap,
        inner_x + 10.0,
        box_y + 66.0,
        box_w - 20.0,
        9.0,
        (tj.unwrap_or(0.0) / 1.8 * 100.0).min(100.0),
        100.0,
        16,
        Some(tj_col),
        false,
    );

    // CACHE LEVERAGE box
    let bx2 = inner_x + box_w + 10.0;
    fill_rrect(pixmap, bx2, box_y, box_w, box_h, 6.0, BG_SUB, 255);
    stroke_rrect(pixmap, bx2, box_y, box_w, box_h, 6.0, 1.0, BORDER_SUB, 255);
    let hit = dash.and_then(|d| d.yield_stats.cache_hit_pct);
    let reuse = dash
        .and_then(|d| d.yield_stats.cache_reuse_x)
        .map(|v| format!("{v:.1}×"))
        .unwrap_or_else(|| "--".into());
    fonts.draw_text(
        pixmap,
        Face::MonoBold,
        12.0,
        bx2 + 10.0,
        box_y + 18.0,
        "CACHE",
        TEXT_MUTED,
    );
    fonts.draw_text_right(
        pixmap,
        Face::MonoBold,
        12.0,
        bx2 + box_w - 10.0,
        box_y + 18.0,
        &reuse,
        CYAN,
    );
    let hit_str = hit
        .map(|v| format!("{v:.1}%"))
        .unwrap_or_else(|| "--".into());
    fonts.draw_text(
        pixmap,
        Face::SansExtra,
        34.0,
        bx2 + 10.0,
        box_y + 56.0,
        &hit_str,
        CYAN,
    );
    draw_seg_bar(
        pixmap,
        bx2 + 10.0,
        box_y + 66.0,
        box_w - 20.0,
        9.0,
        hit.unwrap_or(0.0),
        100.0,
        16,
        Some(CYAN),
        false,
    );

    // Roofline bottleneck callout box
    let call_y = y + 134.0;
    fill_rrect(
        pixmap,
        inner_x,
        call_y,
        w - 28.0,
        30.0,
        4.0,
        hex(0x101524),
        255,
    );
    fill_rect(pixmap, inner_x, call_y, 4.0, 30.0, AMBER, 255);
    let roof = dash
        .map(|d| d.yield_stats.roofline.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("NO DATA");
    fonts.draw_text_fit(
        pixmap,
        Face::Mono,
        13.0,
        inner_x + 12.0,
        call_y + 20.0,
        w - 48.0,
        roof,
        TEXT_MAIN,
    );

    // Session energy ledger
    let sess_y = y + 190.0;
    fonts.draw_text(
        pixmap,
        Face::MonoBold,
        13.0,
        inner_x,
        sess_y,
        "SESSION",
        TEXT_MUTED,
    );
    if let Some(d) = dash {
        let kwh = d.yield_stats.session_energy_wh / 1000.0;
        let out_m = d.yield_stats.session_out_tokens as f64 / 1_000_000.0;
        let per_kwh = if kwh > 0.001 {
            format!(" · {:.2}M/kWh", out_m / kwh)
        } else {
            String::new()
        };
        let sess = format!("{out_m:.2}M · {kwh:.2} kWh{per_kwh}");
        fonts.draw_text_right(
            pixmap,
            Face::Mono,
            13.0,
            x + w - 14.0,
            sess_y,
            &sess,
            TEXT_MAIN,
        );
    } else if let Some(s) = snap {
        let out_m = s.tokens.decoded_total.unwrap_or(0) as f64 / 1_000_000.0;
        let sess = format!("{out_m:.2}M");
        fonts.draw_text_right(
            pixmap,
            Face::Mono,
            13.0,
            x + w - 14.0,
            sess_y,
            &sess,
            TEXT_MAIN,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_middle(
    pixmap: &mut Pixmap,
    fonts: &mut FontBank,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    snap: Option<&WireSnapshot>,
    dash: Option<&DashState>,
) {
    let gap = 10.0;
    let left_w = (w - gap) * 0.605;
    let right_w = w - gap - left_w;

    // LEFT: Multi-Model Kinetic Activity Lanes
    let active_n = dash
        .map(|d| d.lanes.iter().filter(|l| l.active).count())
        .unwrap_or(0);
    let total_n = dash.map(|d| d.lanes.len()).unwrap_or(0);
    let lanes_note = format!("{total_n} loaded · {active_n} active");
    draw_card_shell(
        pixmap,
        fonts,
        x,
        y,
        left_w,
        h,
        "MODELS",
        &lanes_note,
        TEXT_DIM,
    );

    if let Some(d) = dash {
        if d.lanes.is_empty() {
            fonts.draw_text(
                pixmap,
                Face::Mono,
                15.0,
                x + 20.0,
                y + 84.0,
                "No models",
                TEXT_MUTED,
            );
        } else {
            let mut ly = y + 40.0;
            let avail_h = h - 48.0;
            let count = d.lanes.len().min(4);
            let lane_gap = 8.0;
            let max_lane_h = ((avail_h - lane_gap * (count.saturating_sub(1) as f32))
                / count as f32)
                .clamp(62.0, 126.0);
            for (idx, lane) in d.lanes.iter().take(4).enumerate() {
                let col = LANE_COLORS[idx % LANE_COLORS.len()];
                draw_model_lane(
                    pixmap,
                    fonts,
                    x + 14.0,
                    ly,
                    left_w - 28.0,
                    max_lane_h,
                    lane,
                    col,
                );
                ly += max_lane_h + lane_gap;
            }
        }
    }

    // RIGHT: Per-GPU Hardware Deck + Host Pressure
    let rx = x + left_w + gap;
    let caps = snap.map(gpu_caps_summary).unwrap_or_default();
    draw_card_shell(
        pixmap, fonts, rx, y, right_w, h, "HARDWARE", &caps, TEXT_DIM,
    );

    let inner_x = rx + 14.0;
    let inner_w = right_w - 28.0;
    let mut gy = y + 40.0;

    if let Some(s) = snap {
        let gpus = collect_display_gpus(s);
        let card_h = if gpus.len() <= 2 { 86.0 } else { 62.0 };
        for g in gpus.iter().take(3) {
            draw_gpu_card(pixmap, fonts, inner_x, gy, inner_w, card_h, g);
            gy += card_h + 7.0;
        }
        // Host telemetry box at bottom of Hardware Deck
        let host_h = (y + h - 12.0 - gy).max(74.0);
        draw_host_box(pixmap, fonts, inner_x, gy, inner_w, host_h, s);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_model_lane(
    pixmap: &mut Pixmap,
    fonts: &mut FontBank,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    lane: &DashLane,
    accent: Rgb,
) {
    let bg = if lane.active { BG_SUB } else { hex(0x0B0E18) };
    let border_col = if lane.active {
        hex(0x232E47)
    } else {
        hex(0x182034)
    };
    fill_rrect(pixmap, x, y, w, h, 6.0, bg, 255);
    stroke_rrect(pixmap, x, y, w, h, 6.0, 1.0, border_col, 255);
    fill_rect(
        pixmap,
        x,
        y + 3.0,
        4.0,
        h - 6.0,
        if lane.active { accent } else { hex(0x2E4066) },
        255,
    );

    // Header line: pip + name + engine & GPU pills
    fill_circle(pixmap, x + 16.0, y + 19.0, 4.5, accent);
    let gpu_badge = match lane.vram_gb {
        Some(gb) => format!("{} · {gb:.1} GB", lane.gpu_tag),
        None => lane.gpu_tag.clone(),
    };
    let gpu_w = fonts.measure(Face::MonoBold, 11.5, &gpu_badge) + 16.0;
    let eng_w = fonts.measure(Face::MonoBold, 11.5, &lane.engine) + 16.0;
    let right_reserved = gpu_w + eng_w + 26.0;

    fonts.draw_text_fit(
        pixmap,
        Face::SansBold,
        15.0,
        x + 28.0,
        y + 24.0,
        (w - 36.0 - right_reserved).max(120.0),
        &lane.name,
        if lane.active { TEXT_HI } else { TEXT_MAIN },
    );

    let gx = x + w - 10.0 - gpu_w;
    draw_pill(
        pixmap,
        fonts,
        gx,
        y + 7.0,
        22.0,
        11.5,
        &gpu_badge,
        SKY,
        SKY,
        25,
        SKY,
    );
    let ex = gx - 8.0 - eng_w;
    draw_pill(
        pixmap,
        fonts,
        ex,
        y + 7.0,
        22.0,
        11.5,
        &lane.engine,
        TEXT_MAIN,
        hex(0x141C2E),
        255,
        hex(0x2A3652),
    );

    // Specs line
    if !lane.specs.is_empty() {
        fonts.draw_text_fit(
            pixmap,
            Face::Mono,
            12.0,
            x + 16.0,
            y + 45.0,
            w - 32.0,
            &lane.specs,
            TEXT_MUTED,
        );
    }

    // Kinetic body: slots OR cadence waveform
    let body_y = y + 54.0;
    if !lane.slots.is_empty() {
        let mut sy = body_y + 14.0;
        let max_slots = ((h - 58.0) / 22.0).max(1.0) as usize;
        for sl in lane.slots.iter().take(max_slots) {
            let phase_col = match sl.phase.as_str() {
                "DECODE" => CRIMSON,
                "PREFILL" => CYAN,
                _ => TEXT_DIM,
            };
            let is_run = sl.phase != "IDLE";
            fonts.draw_text(pixmap, Face::Mono, 12.5, x + 16.0, sy, &sl.id, TEXT_MUTED);
            let p_lbl = if is_run {
                format!("▶ {}", sl.phase)
            } else {
                sl.phase.clone()
            };
            fonts.draw_text(
                pixmap,
                Face::MonoBold,
                12.5,
                x + 52.0,
                sy,
                &p_lbl,
                phase_col,
            );

            let bar_x = x + 148.0;
            let bar_w = (w - 410.0).max(120.0);
            draw_ctx_bar(
                pixmap,
                bar_x,
                sy - 10.0,
                bar_w,
                10.0,
                f32::from(sl.cached_pct),
                f32::from(sl.new_pct),
                f32::from(sl.out_pct),
                is_run,
            );
            fonts.draw_text_right(
                pixmap,
                Face::Mono,
                12.5,
                x + w - 115.0,
                sy,
                &sl.ctx_text,
                TEXT_MUTED,
            );
            fonts.draw_text_right(
                pixmap,
                Face::MonoBold,
                12.5,
                x + w - 14.0,
                sy,
                &sl.rate_text,
                phase_col,
            );
            sy += 22.0;
        }
    } else {
        // Cadence waveform + run/KV summary + rate/yield summary
        let kv = lane
            .kv_pct
            .map(|p| format!(" · KV {p:.0}%"))
            .unwrap_or_default();
        let run_lbl = if lane.active {
            format!("RUN {} · Q {}{kv}", lane.running.max(1), lane.queued)
        } else {
            format!("IDLE{kv}")
        };
        let wy = body_y + 8.0;
        let wh = (h - 68.0).clamp(20.0, 34.0);
        fonts.draw_text(
            pixmap,
            Face::MonoBold,
            13.0,
            x + 16.0,
            wy + wh * 0.68,
            &run_lbl,
            if lane.active { GOLD } else { TEXT_DIM },
        );

        let wave_x = x + 225.0;
        let rate_reserved = 265.0;
        let wave_w = (w - 240.0 - rate_reserved).max(120.0);
        fill_rrect(pixmap, wave_x, wy, wave_w, wh, 4.0, BG_DARK, 255);
        stroke_rrect(pixmap, wave_x, wy, wave_w, wh, 4.0, 1.0, hex(0x182034), 255);

        let n_bars = lane.cadence.len().max(1);
        let inner_w = wave_w - 8.0;
        let gap = 2.0;
        let bw = ((inner_w - gap * (n_bars.saturating_sub(1) as f32)) / n_bars as f32).max(2.0);
        for (i, &lvl) in lane.cadence.iter().enumerate() {
            let frac = (f32::from(lvl) / 100.0).clamp(0.08, 1.0);
            let bh = (wh - 6.0) * frac;
            let bx = wave_x + 4.0 + i as f32 * (bw + gap);
            let by = wy + wh - 3.0 - bh;
            let col = if lvl > 5 {
                act_color(f32::from(lvl) * 1.1)
            } else {
                hex(0x1B2336)
            };
            fill_rect(pixmap, bx, by, bw, bh, col, 255);
        }

        fonts.draw_text_right(
            pixmap,
            Face::MonoBold,
            13.0,
            x + w - 14.0,
            wy + wh * 0.68,
            &lane.rate_text,
            if lane.active { TEXT_MAIN } else { TEXT_DIM },
        );
    }
}

fn draw_gpu_card(
    pixmap: &mut Pixmap,
    fonts: &mut FontBank,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    gpu: &GpuWire,
) {
    fill_rrect(pixmap, x, y, w, h, 6.0, BG_SUB, 255);
    stroke_rrect(pixmap, x, y, w, h, 6.0, 1.0, BORDER_SUB, 255);

    let title = format!("GPU{} · {}", gpu.index, gpu.name);
    fonts.draw_text_fit(
        pixmap,
        Face::SansBold,
        14.0,
        x + 10.0,
        y + 20.0,
        w - 210.0,
        &title,
        TEXT_HI,
    );

    let badge = gpu_state_badge(gpu);
    let (bfg, bbg, balpha, bbd) = match badge {
        "THERM" | "PWR-BRK" => (TEXT_HI, RED, 90, RED),
        "PWR-CAP" | "HW-SLOW" => (GOLD, AMBER, 35, AMBER),
        "MEM-BW" | "ACTIVE" => (SKY, SKY, 30, SKY),
        _ => (GREEN_HI, GREEN, 30, GREEN),
    };
    let bw = fonts.measure(Face::MonoBold, 11.0, badge) + 16.0;
    draw_pill(
        pixmap,
        fonts,
        x + w - 10.0 - bw,
        y + 5.0,
        20.0,
        11.0,
        badge,
        bfg,
        bbg,
        balpha,
        bbd,
    );

    if let (Some(sm), Some(mm)) = (gpu.sm_mhz, gpu.mem_mhz) {
        let clk = format!("{sm}/{mm} MHz");
        fonts.draw_text_right(
            pixmap,
            Face::Mono,
            11.5,
            x + w - 18.0 - bw,
            y + 19.0,
            &clk,
            TEXT_MUTED,
        );
    }

    let lbl_x = x + 10.0;
    let bar_x = x + 64.0;
    let val_right = x + w - 10.0;
    let bar_w = (w - 256.0).max(100.0);

    // Row 1: SM + MEM BW
    let r1_y = y + 38.0;
    let sm = gpu.gpu_pct.unwrap_or(0.0);
    let mem = gpu.mem_util_pct;
    fonts.draw_text(pixmap, Face::Mono, 12.0, lbl_x, r1_y, "SM", TEXT_MUTED);
    draw_seg_bar(
        pixmap,
        bar_x,
        r1_y - 9.0,
        bar_w,
        8.0,
        sm.max(mem.unwrap_or(0.0)),
        100.0,
        20,
        None,
        false,
    );
    let sm_txt = match mem {
        Some(m) => format!("{sm:.0}% · MEM {m:.0}%"),
        None => format!("{sm:.0}%"),
    };
    fonts.draw_text_right(
        pixmap,
        Face::Mono,
        12.0,
        val_right,
        r1_y,
        &sm_txt,
        TEXT_MAIN,
    );

    // Row 2: VRAM
    let r2_y = y + 56.0;
    let (vu, vt) = (
        gpu.vram_used_bytes.unwrap_or(0) as f32 / (1024.0 * 1024.0 * 1024.0),
        gpu.vram_total_bytes.unwrap_or(1) as f32 / (1024.0 * 1024.0 * 1024.0),
    );
    let vpct = (vu / vt.max(0.1) * 100.0).clamp(0.0, 100.0);
    fonts.draw_text(pixmap, Face::Mono, 12.0, lbl_x, r2_y, "VRAM", TEXT_MUTED);
    draw_seg_bar(
        pixmap,
        bar_x,
        r2_y - 9.0,
        bar_w,
        8.0,
        vpct,
        100.0,
        20,
        Some(SKY),
        false,
    );
    let v_txt = format!("{vu:.1}/{vt:.0}G ({vpct:.0}%)");
    fonts.draw_text_right(pixmap, Face::Mono, 12.0, val_right, r2_y, &v_txt, TEXT_MAIN);

    // Row 3: PWR + TEMP
    if h >= 76.0 {
        let r3_y = y + 74.0;
        let gw = gpu.gpu_w.unwrap_or(0.0);
        let gl = gpu.gpu_limit_w.unwrap_or(300.0).max(1.0);
        let gc = gpu.gpu_c.unwrap_or(0.0);
        let strain = ((gc - 35.0) / 35.0 * 100.0).clamp(0.0, 125.0);
        fonts.draw_text(pixmap, Face::Mono, 12.0, lbl_x, r3_y, "PWR", TEXT_MUTED);
        draw_seg_bar(
            pixmap,
            bar_x,
            r3_y - 9.0,
            bar_w,
            8.0,
            gw,
            gl,
            20,
            None,
            false,
        );
        let deg_txt = format!("{gc:.0}°C");
        let deg_w = fonts.measure(Face::MonoBold, 12.5, &deg_txt);
        fonts.draw_text_right(
            pixmap,
            Face::MonoBold,
            12.5,
            val_right,
            r3_y,
            &deg_txt,
            act_color(strain),
        );
        let w_txt = format!("{gw:.0}/{gl:.0}W · ");
        fonts.draw_text_right(
            pixmap,
            Face::Mono,
            12.0,
            val_right - deg_w,
            r3_y,
            &w_txt,
            TEXT_MAIN,
        );
    }
}

fn draw_host_box(
    pixmap: &mut Pixmap,
    fonts: &mut FontBank,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    snap: &WireSnapshot,
) {
    fill_rrect(pixmap, x, y, w, h, 6.0, hex(0x0B0E18), 255);
    stroke_rrect(pixmap, x, y, w, h, 6.0, 1.0, hex(0x182034), 255);

    let host = &snap.host;
    let lx = x + 10.0;
    let rx = x + w - 10.0;
    let step = ((h - 12.0) / 4.0).clamp(16.0, 20.0);
    let mut ry = y + 18.0;

    // CPU
    fonts.draw_text(pixmap, Face::MonoBold, 12.0, lx, ry, "CPU", TEXT_MUTED);
    let cpu_s = format!(
        "{:.0}% avg · {:.0}% top · {} · {}",
        host.cpu_pct.unwrap_or(0.0),
        host.cpu_topk_pct.unwrap_or(0.0),
        host.cpu_c
            .map(|c| format!("{c:.0}°C"))
            .unwrap_or_else(|| "--".into()),
        host.cpu_w
            .map(|w| format!("{w:.0}W"))
            .unwrap_or_else(|| "--".into()),
    );
    fonts.draw_text_right(pixmap, Face::Mono, 12.0, rx, ry, &cpu_s, TEXT_MAIN);
    ry += step;

    // RAM + SWAP
    fonts.draw_text(pixmap, Face::MonoBold, 12.0, lx, ry, "RAM", TEXT_MUTED);
    let mu = host.mem_used_bytes.unwrap_or(0) as f64 / (1024.0 * 1024.0 * 1024.0);
    let mt = host.mem_total_bytes.unwrap_or(1) as f64 / (1024.0 * 1024.0 * 1024.0);
    let su = host.swap_used_bytes.unwrap_or(0) as f64 / (1024.0 * 1024.0 * 1024.0);
    let st = host.swap_total_bytes.unwrap_or(0) as f64 / (1024.0 * 1024.0 * 1024.0);
    let ram_s = format!(
        "{mu:.0}/{mt:.0} GB ({:.0}%) · SWAP {su:.1}/{st:.0}G",
        host.mem_pct.unwrap_or(0.0)
    );
    fonts.draw_text_right(pixmap, Face::Mono, 12.0, rx, ry, &ram_s, TEXT_MAIN);
    ry += step;

    // I/O + PSI
    fonts.draw_text(pixmap, Face::MonoBold, 12.0, lx, ry, "I/O", TEXT_MUTED);
    let io_s = format!(
        "DISK R {} W {} · NET RX {} TX {} · PSI {:.1}/{:.1}/{:.1}%",
        format_bps(host.disk_read_bps.unwrap_or(0.0)),
        format_bps(host.disk_write_bps.unwrap_or(0.0)),
        format_bps(host.net_rx_bps.unwrap_or(0.0)),
        format_bps(host.net_tx_bps.unwrap_or(0.0)),
        host.cpu_psi_pct.unwrap_or(0.0),
        host.mem_psi_pct.unwrap_or(0.0),
        host.io_psi_pct.unwrap_or(0.0),
    );
    fonts.draw_text_right(pixmap, Face::Mono, 11.5, rx, ry, &io_s, TEXT_MAIN);
    ry += step;

    // FANS
    if ry <= y + h - 4.0 {
        fonts.draw_text(pixmap, Face::MonoBold, 12.0, lx, ry, "FANS", TEXT_MUTED);
        let fans_s = if snap.fan_rows.is_empty() {
            "none".into()
        } else {
            let list: Vec<String> = snap
                .fan_rows
                .iter()
                .take(5)
                .map(|f| {
                    let rpm = f
                        .rpm
                        .map(|r| format!("{:.1}k", r as f32 / 1000.0))
                        .unwrap_or_else(|| "--".into());
                    format!("{} {rpm}", f.label)
                })
                .collect();
            let pwm = snap
                .fan_rows
                .iter()
                .filter_map(|f| f.pwm)
                .max()
                .map(|p| format!(" ({:.0}% PWM)", f32::from(p) / 255.0 * 100.0))
                .unwrap_or_default();
            format!("{}{pwm}", list.join(" · "))
        };
        fonts.draw_text_right(pixmap, Face::Mono, 11.5, rx, ry, &fans_s, TEXT_MAIN);
    }
}

fn draw_timeline(
    pixmap: &mut Pixmap,
    fonts: &mut FontBank,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    dash: Option<&DashState>,
) {
    draw_card_shell(pixmap, fonts, x, y, w, h, "TIMELINE", "", TEXT_DIM);
    draw_legend_right(
        pixmap,
        fonts,
        x + w - 14.0,
        y + 22.0,
        &[
            (CRIMSON, "WRITE"),
            (CYAN, "READ"),
            (GOLD, "HEAT"),
            (GREEN, "YIELD"),
        ],
    );

    let plot_x = x + 64.0;
    let plot_y = y + 38.0;
    let plot_w = w - 78.0;
    let plot_h = h - 48.0;
    fill_rrect(pixmap, plot_x, plot_y, plot_w, plot_h, 4.0, BG_DARK, 255);

    let mid_y = plot_y + plot_h * 0.54;
    let top_h = mid_y - plot_y - 6.0;
    let bot_h = plot_y + plot_h - mid_y - 16.0;

    // Gridlines
    for gy in [
        plot_y + 6.0,
        plot_y + top_h * 0.5 + 6.0,
        mid_y,
        mid_y + bot_h * 0.5,
        mid_y + bot_h,
    ] {
        hline(pixmap, plot_x, gy, plot_w, hex(0x161E30));
    }

    let (w_ceil, r_ceil) = dash
        .map(|d| {
            (
                d.speed.write_ceiling.max(10.0),
                d.speed.read_ceiling.max(100.0),
            )
        })
        .unwrap_or((250.0, 1500.0));

    // Left axis labels
    fonts.draw_text_right(
        pixmap,
        Face::Mono,
        11.5,
        plot_x - 8.0,
        plot_y + 12.0,
        &format!("{w_ceil:.0}"),
        TEXT_DIM,
    );
    fonts.draw_text_right(
        pixmap,
        Face::Mono,
        11.5,
        plot_x - 8.0,
        plot_y + top_h * 0.5 + 10.0,
        &format!("{:.0}", w_ceil * 0.5),
        TEXT_DIM,
    );
    fonts.draw_text_right(
        pixmap,
        Face::MonoBold,
        11.5,
        plot_x - 8.0,
        mid_y + 4.0,
        "now",
        TEXT_MUTED,
    );
    fonts.draw_text_right(
        pixmap,
        Face::Mono,
        11.5,
        plot_x - 8.0,
        mid_y + bot_h * 0.5 + 4.0,
        &format!("{:.0}", r_ceil * 0.5),
        TEXT_DIM,
    );
    fonts.draw_text_right(
        pixmap,
        Face::Mono,
        11.5,
        plot_x - 8.0,
        mid_y + bot_h + 4.0,
        &format!("{r_ceil:.0}"),
        TEXT_DIM,
    );

    let cols = 160usize;
    let col_w = plot_w / cols as f32;
    let mut thermal_pts = Vec::with_capacity(cols);

    if let Some(d) = dash {
        for (i, pt) in d.timeline.iter().take(cols).enumerate() {
            let cx = plot_x + i as f32 * col_w;
            let bar_w = (col_w - 2.0).max(2.0);
            let wn = (pt.write_tps / w_ceil).clamp(0.0, 1.0);
            if wn > 0.01 {
                let bh = wn * top_h;
                fill_rect(
                    pixmap,
                    cx + 1.0,
                    mid_y - bh,
                    bar_w,
                    bh,
                    act_color(wn * 108.0),
                    255,
                );
            }
            let rn = (pt.read_tps / r_ceil).clamp(0.0, 1.0);
            if rn > 0.01 {
                let bh = rn * bot_h;
                fill_rect(pixmap, cx + 1.0, mid_y + 2.0, bar_w, bh, CYAN, 195);
            }
            // Yield efficiency heatmap strip at bottom edge
            let y_col = if pt.yield_tok_j > 1.1 {
                GREEN
            } else if pt.yield_tok_j > 0.5 {
                AMBER
            } else if pt.yield_tok_j > 0.05 {
                CRIMSON
            } else {
                hex(0x131927)
            };
            fill_rect(
                pixmap,
                cx + 1.0,
                plot_y + plot_h - 10.0,
                bar_w,
                7.0,
                y_col,
                255,
            );

            let tn = (pt.thermal_pct / 125.0).clamp(0.0, 1.0);
            thermal_pts.push((cx + col_w * 0.5, mid_y - tn * top_h));
        }
    }

    stroke_polyline(pixmap, &thermal_pts, 2.6, GOLD);

    // Crisp dark-pill time marks along midline
    for &(idx, lbl) in &[
        (0usize, "now"),
        (30, "-1m"),
        (60, "-2m"),
        (90, "-3m"),
        (120, "-4m"),
        (150, "-5m"),
    ] {
        let mx = plot_x + idx as f32 * col_w + 3.0;
        let tw = fonts.measure(Face::MonoBold, 11.5, lbl);
        fill_rrect(
            pixmap,
            mx - 3.0,
            mid_y - 14.0,
            tw + 6.0,
            14.0,
            3.0,
            BG_DARK,
            230,
        );
        fonts.draw_text(
            pixmap,
            Face::MonoBold,
            11.5,
            mx,
            mid_y - 3.0,
            lbl,
            TEXT_MAIN,
        );
    }
}

fn draw_recent(
    pixmap: &mut Pixmap,
    fonts: &mut FontBank,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    dash: Option<&DashState>,
) {
    draw_card_shell(pixmap, fonts, x, y, w, h, "RECENT", "", TEXT_DIM);
    draw_legend_right(
        pixmap,
        fonts,
        x + w - 14.0,
        y + 22.0,
        &[(hex(0x2648F0), "cache"), (SKY, "new"), (GOLD, "out")],
    );

    // Column X anchors across 1892px width
    let c_id = x + 16.0;
    let c_time = x + 82.0;
    let c_model = x + 178.0;
    let c_state = x + 530.0;
    let c_prompt_r = x + 760.0;
    let c_cache_r = x + 865.0;
    let c_new_r = x + 975.0;
    let c_out_r = x + 1085.0;
    let c_write_r = x + 1210.0;
    let c_yield_r = x + 1345.0;
    let c_dur_r = x + 1445.0;
    let c_bar = x + 1470.0;
    let bar_w = x + w - 16.0 - c_bar;

    let hy = y + 50.0;
    fonts.draw_text(pixmap, Face::MonoBold, 12.0, c_id, hy, "ID", TEXT_DIM);
    fonts.draw_text(pixmap, Face::MonoBold, 12.0, c_time, hy, "TIME", TEXT_DIM);
    fonts.draw_text(pixmap, Face::MonoBold, 12.0, c_model, hy, "MODEL", TEXT_DIM);
    fonts.draw_text(pixmap, Face::MonoBold, 12.0, c_state, hy, "STATE", TEXT_DIM);
    fonts.draw_text_right(
        pixmap,
        Face::MonoBold,
        12.0,
        c_prompt_r,
        hy,
        "PROMPT",
        TEXT_DIM,
    );
    fonts.draw_text_right(
        pixmap,
        Face::MonoBold,
        12.0,
        c_cache_r,
        hy,
        "CACHE",
        TEXT_DIM,
    );
    fonts.draw_text_right(pixmap, Face::MonoBold, 12.0, c_new_r, hy, "NEW", TEXT_DIM);
    fonts.draw_text_right(pixmap, Face::MonoBold, 12.0, c_out_r, hy, "OUT", TEXT_DIM);
    fonts.draw_text_right(pixmap, Face::MonoBold, 12.0, c_write_r, hy, "t/s", TEXT_DIM);
    fonts.draw_text_right(
        pixmap,
        Face::MonoBold,
        12.0,
        c_yield_r,
        hy,
        "YIELD",
        TEXT_DIM,
    );
    fonts.draw_text_right(pixmap, Face::MonoBold, 12.0, c_dur_r, hy, "DUR", TEXT_DIM);
    fonts.draw_text(pixmap, Face::MonoBold, 12.0, c_bar, hy, "MIX", TEXT_DIM);
    hline(pixmap, x + 12.0, y + 57.0, w - 24.0, DIVIDER);

    let Some(d) = dash else {
        return;
    };
    let row_h = 23.0;
    let max_rows = ((h - 64.0) / row_h).max(1.0) as usize;
    let mut ry = y + 76.0;
    for row in d.recent.iter().take(max_rows) {
        if row.live {
            fill_rrect(
                pixmap,
                x + 10.0,
                ry - 15.0,
                w - 20.0,
                row_h - 1.0,
                3.0,
                CRIMSON,
                22,
            );
        }
        let dot_col = d
            .lanes
            .iter()
            .position(|l| {
                l.id == row.model
                    || l.name == row.model
                    || (!l.id.is_empty() && row.model.contains(&l.id))
                    || (!row.model.is_empty() && l.id.contains(&row.model))
            })
            .map(|idx| LANE_COLORS[idx % LANE_COLORS.len()])
            .unwrap_or(SKY);

        fonts.draw_text(
            pixmap,
            Face::Mono,
            13.0,
            c_id,
            ry,
            &row.id.to_string(),
            TEXT_DIM,
        );
        fonts.draw_text(pixmap, Face::Mono, 13.0, c_time, ry, &row.time, TEXT_MUTED);
        fill_circle(pixmap, c_model + 5.0, ry - 4.5, 4.0, dot_col);
        fonts.draw_text_fit(
            pixmap,
            Face::Mono,
            13.0,
            c_model + 15.0,
            ry,
            c_state - c_model - 24.0,
            &row.model,
            TEXT_MAIN,
        );

        let st_col = if row.err {
            RED
        } else if row.live {
            CRIMSON
        } else {
            GREEN_HI
        };
        let st_txt = if row.live {
            format!("▶ {}", row.state)
        } else {
            row.state.clone()
        };
        fonts.draw_text(pixmap, Face::MonoBold, 13.0, c_state, ry, &st_txt, st_col);

        fonts.draw_text_right(
            pixmap,
            Face::Mono,
            13.0,
            c_prompt_r,
            ry,
            &comma_u64(row.prompt_tok),
            TEXT_MAIN,
        );
        let cache_s = if row.cached_unknown || row.prompt_tok == 0 {
            "--".into()
        } else {
            format!(
                "{:.1}%",
                row.cached_tok as f64 / row.prompt_tok as f64 * 100.0
            )
        };
        fonts.draw_text_right(pixmap, Face::Mono, 13.0, c_cache_r, ry, &cache_s, CYAN);
        fonts.draw_text_right(
            pixmap,
            Face::Mono,
            13.0,
            c_new_r,
            ry,
            &comma_u64(row.new_tok),
            TEXT_MAIN,
        );
        let out_s = if row.live {
            format!("{}+", comma_u64(row.output_tok))
        } else {
            comma_u64(row.output_tok)
        };
        fonts.draw_text_right(pixmap, Face::Mono, 13.0, c_out_r, ry, &out_s, GOLD);

        let w_s = match row.write_tps {
            Some(v) => format!("{}{:.0}", if row.write_approx { "~" } else { "" }, v),
            None => "--".into(),
        };
        fonts.draw_text_right(pixmap, Face::MonoBold, 13.0, c_write_r, ry, &w_s, CRIMSON);

        let y_s = match row.yield_tok_j {
            Some(v) => format!("{v:.2} t/J"),
            None => "--".into(),
        };
        fonts.draw_text_right(pixmap, Face::MonoBold, 13.0, c_yield_r, ry, &y_s, GREEN);
        fonts.draw_text_right(pixmap, Face::Mono, 13.0, c_dur_r, ry, &row.dur, TEXT_MUTED);

        let total = row.prompt_tok.saturating_add(row.output_tok).max(1) as f32;
        let cp = if row.cached_unknown {
            0.0
        } else {
            (row.cached_tok as f32 / total) * 100.0
        };
        let np = (row.new_tok as f32 / total) * 100.0;
        let op = (row.output_tok as f32 / total) * 100.0;
        draw_ctx_bar(pixmap, c_bar, ry - 10.0, bar_w, 10.0, cp, np, op, row.live);

        ry += row_h;
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_footer(
    pixmap: &mut Pixmap,
    fonts: &mut FontBank,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    snap: Option<&WireSnapshot>,
    dash: Option<&DashState>,
) {
    fill_rrect(pixmap, x, y, w, h, 6.0, hex(0x080B13), 255);
    stroke_rrect(pixmap, x, y, w, h, 6.0, 1.0, hex(0x182033), 255);

    let mut cx = x + 14.0;
    let by = y + 20.0;
    if let Some(sources) = snap.and_then(|s| s.sources) {
        for (name, sw) in sources.entries() {
            fonts.draw_text(pixmap, Face::Mono, 12.0, cx, by, name, TEXT_MUTED);
            cx += fonts.measure(Face::Mono, 12.0, name) + 5.0;
            let (word, col) = match sw {
                Some(s) if s.up => {
                    let lat = s
                        .latency_s
                        .map(|sec| format!("ok {:.0}ms", sec * 1000.0))
                        .unwrap_or_else(|| "ok".into());
                    (lat, GREEN)
                }
                Some(_) => ("down".into(), RED),
                None => ("--".into(), TEXT_DIM),
            };
            fonts.draw_text(pixmap, Face::MonoBold, 12.0, cx, by, &word, col);
            cx += fonts.measure(Face::MonoBold, 12.0, &word) + 16.0;
        }
    } else {
        fonts.draw_text(pixmap, Face::Mono, 12.0, cx, by, "No snapshot", AMBER);
    }

    let led_str = match (
        snap.and_then(|s| s.host.thermal_pct),
        snap.and_then(|s| s.host.thermal_source.as_deref()),
    ) {
        (Some(p), Some(src)) => format!("LED {p:.0}% {src}"),
        _ => "LED --".into(),
    };
    let seq = snap.map(|s| s.seq).unwrap_or(0);
    let errs = dash.map(|d| d.health_errors).unwrap_or(0);
    let right = format!("{led_str}  |  #{seq}  |  err {errs}");
    fonts.draw_text_right(
        pixmap,
        Face::Mono,
        12.0,
        x + w - 14.0,
        by,
        &right,
        if errs > 0 { AMBER } else { TEXT_MAIN },
    );
}

fn draw_legend_right(
    pixmap: &mut Pixmap,
    fonts: &mut FontBank,
    mut rx: f32,
    baseline_y: f32,
    items: &[(Rgb, &str)],
) {
    for &(col, label) in items.iter().rev() {
        let tw = fonts.measure(Face::MonoBold, 12.0, label);
        rx -= tw;
        fonts.draw_text(pixmap, Face::MonoBold, 12.0, rx, baseline_y, label, col);
        rx -= 13.0;
        fill_rrect(pixmap, rx, baseline_y - 9.0, 9.0, 9.0, 2.0, col, 255);
        rx -= 18.0;
    }
}

fn collect_temp_chips(snap: &WireSnapshot) -> Vec<(String, f32, f32)> {
    let mut out = Vec::new();
    let mut nv_idx = 0usize;
    let mut saw_cpu = false;
    let mut saw_cool = false;
    let mut saw_vrm = false;
    let mut saw_nic = false;
    for t in &snap.temps {
        let c = f32::from(t.tenths) / 10.0;
        if t.chip == "k10temp" || t.chip == "coretemp" {
            if !saw_cpu {
                saw_cpu = true;
                out.push((
                    "CPU".into(),
                    c,
                    ((c - 48.0) / 34.0 * 100.0).clamp(0.0, 125.0),
                ));
            }
        } else if t.chip.starts_with("z53") || t.chip.contains("kraken") {
            if !saw_cool {
                saw_cool = true;
                out.push((
                    "COOL".into(),
                    c,
                    ((c - 27.0) / 11.0 * 100.0).clamp(0.0, 125.0),
                ));
            }
        } else if t.chip.starts_with("nvme") && t.sensor.eq_ignore_ascii_case("Composite") {
            out.push((
                format!("NV{nv_idx}"),
                c,
                ((c - 40.0) / 25.0 * 100.0).clamp(0.0, 125.0),
            ));
            nv_idx += 1;
        } else if (t.chip.starts_with("nct") || t.chip.starts_with("it87"))
            && t.sensor.starts_with("AUXTIN1")
            && !saw_vrm
        {
            saw_vrm = true;
            out.push((
                "VRM".into(),
                c,
                ((c - 40.0) / 35.0 * 100.0).clamp(0.0, 125.0),
            ));
        } else if (t.chip.starts_with("r8169")
            || t.chip.starts_with("igc")
            || t.chip.starts_with("igb"))
            && !saw_nic
        {
            saw_nic = true;
            out.push((
                "NIC".into(),
                c,
                ((c - 40.0) / 35.0 * 100.0).clamp(0.0, 125.0),
            ));
        }
    }
    if out.is_empty() {
        if let Some(c) = snap.host.cpu_c {
            out.push((
                "CPU".into(),
                c,
                ((c - 48.0) / 34.0 * 100.0).clamp(0.0, 125.0),
            ));
        }
        if let Some(c) = snap.host.coolant_c {
            out.push((
                "COOL".into(),
                c,
                ((c - 27.0) / 11.0 * 100.0).clamp(0.0, 125.0),
            ));
        }
    }
    out
}

fn collect_display_gpus(snap: &WireSnapshot) -> Vec<GpuWire> {
    if !snap.gpus.is_empty() {
        return snap.gpus.clone();
    }
    if snap.host.gpu_pct.is_some() || snap.host.gpu_c.is_some() {
        return vec![GpuWire {
            index: 0,
            uuid: "GPU-0".into(),
            pci: String::new(),
            label: "GPU0".into(),
            name: "Primary GPU".into(),
            gpu_pct: snap.host.gpu_pct,
            gpu_c: snap.host.gpu_c,
            gpu_w: snap.host.gpu_w,
            gpu_limit_w: snap.host.gpu_limit_w,
            vram_used_bytes: snap.host.vram_used_bytes,
            vram_total_bytes: snap.host.vram_total_bytes,
            ..GpuWire::default()
        }];
    }
    Vec::new()
}

fn gpu_caps_summary(snap: &WireSnapshot) -> String {
    if snap.gpus.is_empty() {
        return snap
            .host
            .gpu_limit_w
            .map(|l| format!("{l:.0}W"))
            .unwrap_or_default();
    }
    let parts: Vec<String> = snap
        .gpus
        .iter()
        .filter_map(|g| {
            let lim = g.gpu_limit_w?;
            let lbl = if g.label.is_empty() {
                format!("G{}", g.index)
            } else {
                g.label.clone()
            };
            Some(format!("{lbl} {lim:.0}W"))
        })
        .collect();
    parts.join(" · ")
}

fn gpu_state_badge(gpu: &GpuWire) -> &'static str {
    let bits = gpu.throttle_bits.unwrap_or(0);
    if bits & 0x60 != 0 {
        return "THERM";
    }
    if bits & 0x80 != 0 {
        return "PWR-BRK";
    }
    if bits & 0x08 != 0 {
        return "HW-SLOW";
    }
    if bits & 0x04 != 0 {
        return "PWR-CAP";
    }
    if gpu.mem_util_pct.is_some_and(|m| m >= 75.0) && gpu.gpu_pct.is_some_and(|s| s < 75.0) {
        return "MEM-BW";
    }
    if gpu.gpu_pct.is_some_and(|s| s >= 10.0) || gpu.mem_util_pct.is_some_and(|m| m >= 10.0) {
        return "ACTIVE";
    }
    "IDLE"
}

fn format_tps(v: f32) -> String {
    if v >= 1000.0 {
        format!("{:.1}k", v / 1000.0)
    } else if v >= 100.0 {
        format!("{v:.0}")
    } else {
        format!("{v:.1}")
    }
}

fn format_bps(bps: f32) -> String {
    if bps >= 1_000_000_000.0 {
        format!("{:.1}GB/s", bps / 1_000_000_000.0)
    } else if bps >= 1_000_000.0 {
        format!("{:.1}MB/s", bps / 1_000_000.0)
    } else if bps >= 1_000.0 {
        format!("{:.0}KB/s", bps / 1_000.0)
    } else {
        format!("{bps:.0}B/s")
    }
}

fn format_uptime(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    if h >= 24 {
        format!("{}d{}h", h / 24, h % 24)
    } else if h > 0 {
        format!("{h}h{m:02}m")
    } else {
        format!("{m}m{:02}s", secs % 60)
    }
}

fn format_wall_hms(ms: u64) -> String {
    let total_s = ms / 1000;
    let h = (total_s / 3600) % 24;
    let m = (total_s / 60) % 60;
    let s = total_s % 60;
    format!("{h:02}:{m:02}:{s:02} UTC")
}

fn compact_num(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn comma_u64(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

/// Minimum WCAG contrast against [`BG_PAGE`] the heat readout must hold.
const MIN_HEAT_CONTRAST: f32 = 4.5;

/// Linear-light value of one sRGB channel (`0..=255`).
fn srgb_linear(v: u8) -> f32 {
    let c = f32::from(v) / 255.0;
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// sRGB relative luminance (`0.0..=1.0`) of `c`.
fn relative_luminance(c: Rgb) -> f32 {
    0.2126 * srgb_linear(c.r) + 0.7152 * srgb_linear(c.g) + 0.0722 * srgb_linear(c.b)
}

/// WCAG contrast ratio between two opaque colours (`1.0..=21.0`).
fn contrast_ratio(a: Rgb, b: Rgb) -> f32 {
    let la = relative_luminance(a);
    let lb = relative_luminance(b);
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

/// Blend `c` toward white by `t` (`0.0` keeps `c`, `1.0` is white), preserving
/// the hue of the original ramp while raising its luminance.
fn blend_toward_white(c: Rgb, t: f32) -> Rgb {
    let lift = |v: u8| (f32::from(v) + (255.0 - f32::from(v)) * t).round() as u8;
    Rgb {
        r: lift(c.r),
        g: lift(c.g),
        b: lift(c.b),
    }
}

/// Legible readout variant of [`aura_color`]: the physical Aura ramp runs from
/// deep blue through purple to red, and its cool/mid stops are too dark to read
/// on the near-black page. Wherever the ramp falls below [`MIN_HEAT_CONTRAST`],
/// blend it toward white just enough to clear that floor, keeping the hue and
/// the ramp continuous across the whole `0..=125` range (no cutoff at 50 %).
fn heat_readout_color(pct: f32) -> Rgb {
    let c = aura_color(pct);
    if contrast_ratio(c, BG_PAGE) >= MIN_HEAT_CONTRAST {
        return c;
    }
    // Smallest white blend that clears the floor: luminance rises monotonically
    // with `t`, so bisect. 16 steps resolve `t` far below one 8-bit step.
    let (mut lo, mut hi) = (0.0f32, 1.0f32);
    for _ in 0..16 {
        let mid = 0.5 * (lo + hi);
        if contrast_ratio(blend_toward_white(c, mid), BG_PAGE) >= MIN_HEAT_CONTRAST {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    blend_toward_white(c, hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demo::demo_scene;

    #[test]
    fn renders_demo_frame_cleanly_at_1080p() {
        let (snap, dash) = demo_scene();
        let mut pixmap = Pixmap::new(WIDTH, HEIGHT).expect("pixmap");
        let mut fonts = FontBank::load();
        render_frame(&mut pixmap, &mut fonts, Some(&snap), Some(&dash), "THERMAL");
        // Verify non-blank pixels across top, middle, and bottom zones.
        let non_bg = pixmap
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] != BG_PAGE.r || px[1] != BG_PAGE.g || px[2] != BG_PAGE.b)
            .count();
        assert!(
            non_bg > 500_000,
            "expected rich rendered frame, got {non_bg} lit pixels"
        );
    }

    #[test]
    fn cool_heat_readout_stays_bright() {
        // Sweep the whole 0..=125 ramp: the old `b < r` cutoff dropped 51–80 %
        // to ~2.16:1, so every integer step must now hold the contrast floor.
        let mut worst = f32::INFINITY;
        for pct in 0..=125 {
            let c = heat_readout_color(pct as f32);
            let cr = contrast_ratio(c, BG_PAGE);
            worst = worst.min(cr);
            assert!(
                cr >= MIN_HEAT_CONTRAST,
                "{pct}% readout contrast {cr:.2}:1 below floor: {c:?}"
            );
        }
        assert!(worst >= MIN_HEAT_CONTRAST, "worst contrast {worst:.2}:1");
        for pct in 51..=80 {
            let cr = contrast_ratio(heat_readout_color(pct as f32), BG_PAGE);
            assert!(cr >= MIN_HEAT_CONTRAST, "{pct}% dropped to {cr:.2}:1");
        }
    }

    #[test]
    fn renders_gracefully_with_no_data() {
        let mut pixmap = Pixmap::new(WIDTH, HEIGHT).expect("pixmap");
        let mut fonts = FontBank::load();
        render_frame(&mut pixmap, &mut fonts, None, None, "THERMAL");
        assert_eq!(pixmap.width(), WIDTH);
        assert_eq!(pixmap.height(), HEIGHT);
    }
}
