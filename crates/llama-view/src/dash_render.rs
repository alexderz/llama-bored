//! Native five-zone v0.10.1 terminal dashboard.
//!
//! Draws exactly `cols × rows` cells from llama-watch's content-free
//! `snapshot.json` and `dash.json`. Every character is single width, so a
//! terminal never wraps or drifts a column. There are no file writes here.
//!
//! Zones: the top strip, SPEED/EFFORT/TEMPS pillars, MODELS/HARDWARE, the
//! TIMELINE, RECENT, and a footer. Small panes get a compact summary instead.

use llama_core::color::{Rgb, act_color};
use llama_core::dash::{DashLane, DashRecentRow, DashState};
use llama_core::temps::{TempEntry, collect_all_temps};
use llama_core::wire::{AiWire, GpuWire, ModelState, WireSnapshot};

use crate::screen::{Cell, Color, Screen};

const PAGE: Color = Color::Rgb(0x05, 0x06, 0x0B);
const CARD: Color = Color::Rgb(0x0A, 0x0D, 0x16);
const SUB: Color = Color::Rgb(0x0E, 0x12, 0x20);
const BORDER: Color = Color::Rgb(0x1C, 0x24, 0x38);
const TEXT_HI: Color = Color::Rgb(0xFF, 0xFF, 0xFF);
const TEXT_MAIN: Color = Color::Rgb(0xDC, 0xE4, 0xF5);
const TEXT_MUTED: Color = Color::Rgb(0x8B, 0x97, 0xB3);
const TEXT_DIM: Color = Color::Rgb(0x63, 0x70, 0x8E);
const CRIMSON: Color = Color::Rgb(0xF2, 0x1E, 0x5A);
const CYAN: Color = Color::Rgb(0x50, 0xC8, 0xF0);
const SKY: Color = Color::Rgb(0x38, 0xBD, 0xF8);
const GREEN: Color = Color::Rgb(0x30, 0xD1, 0x58);
const AMBER: Color = Color::Rgb(0xFF, 0xB0, 0x30);
const GOLD: Color = Color::Rgb(0xFF, 0xD0, 0x50);
const RED: Color = Color::Rgb(0xFF, 0x2A, 0x14);
const MAGENTA: Color = Color::Rgb(0xC2, 0x1C, 0xC8);

const LANE_COLORS: [Color; 6] = [CRIMSON, SKY, AMBER, GREEN, CYAN, GOLD];
const EIGHTHS: [char; 9] = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// Render one dashboard frame at exactly `pane`. No panics for any size.
pub fn render_dash(
    pane: (u16, u16),
    snap: Option<&WireSnapshot>,
    dash: Option<&DashState>,
) -> Screen {
    let cols = pane.0.max(1);
    let rows = pane.1.max(1);
    if cols < 60 || rows < 16 {
        return tiny(cols, rows, snap, dash);
    }
    let mut canvas = Canvas::new(cols, rows);
    let state = status(dash, snap);
    let heat = heat_pct(snap);
    draw_top(&mut canvas, &state, snap, dash, heat);

    let wide = cols >= 102;
    let hero_h = if wide {
        if rows >= 30 { 7 } else { 6 }
    } else {
        4
    };
    let mut y = 1;
    draw_hero(
        &mut canvas,
        Rect::new(0, y, usize::from(cols), hero_h),
        snap,
        dash,
        heat,
        wide,
    );
    y += hero_h;

    if !wide {
        // TEMPS spans the full width under the two hero pillars, so every
        // sensor still fits on an 80x24 terminal.
        let mut temps_h = if (19..22).contains(&rows) { 6 } else { 5 };
        temps_h = temps_h.min(usize::from(rows).saturating_sub(y + 1));
        if temps_h >= 3 {
            draw_temps(
                &mut canvas,
                Rect::new(0, y, usize::from(cols), temps_h),
                snap,
            );
            y += temps_h;
        }
    }

    let timeline_h = if rows >= 30 {
        if rows >= 40 { 10 } else { 8 }
    } else {
        0
    };
    let footer_y = usize::from(rows) - 1;
    let timeline_h = timeline_h.min(footer_y.saturating_sub(y).saturating_sub(5));
    let available = footer_y.saturating_sub(y).saturating_sub(timeline_h);
    let (middle_h, recent_h) = if rows >= 22 && available >= 10 {
        // Narrow panes stack HARDWARE under MODELS, so both need four rows
        // (a header, GPU0 and GPU1) and RECENT keeps five (header plus two
        // requests): eight rows for the middle band on an 80x24 terminal.
        let middle = if !wide && available >= 12 {
            ((available * 3) / 5).clamp(8, 16)
        } else {
            ((available * 3) / 5).clamp(7, 16)
        }
        .min(available.saturating_sub(4));
        (middle, available - middle)
    } else {
        (available, 0)
    };
    if middle_h >= 3 {
        draw_middle(
            &mut canvas,
            Rect::new(0, y, usize::from(cols), middle_h),
            snap,
            dash,
            cols >= 102,
        );
    }
    // Five zones top to bottom: strip, pillars, MODELS/HARDWARE, TIMELINE,
    // RECENT, footer — the same order llama-screen draws.
    let timeline_y = y + middle_h;
    if timeline_h >= 6 {
        draw_timeline(
            &mut canvas,
            Rect::new(0, timeline_y, usize::from(cols), timeline_h),
            dash,
        );
    }
    if recent_h >= 3 {
        draw_recent(
            &mut canvas,
            Rect::new(0, timeline_y + timeline_h, usize::from(cols), recent_h),
            dash,
        );
    }
    draw_footer(&mut canvas, usize::from(rows) - 1, snap, dash, heat, &state);
    canvas.into_screen()
}

// ---------------------------------------------------------------------------
// Canvas

struct Canvas {
    cols: usize,
    rows: usize,
    cells: Vec<Cell>,
}

impl Canvas {
    fn new(cols: u16, rows: u16) -> Self {
        let cols = usize::from(cols);
        let rows = usize::from(rows);
        Self {
            cols,
            rows,
            cells: vec![Cell::new(' ', TEXT_MAIN, PAGE); cols.saturating_mul(rows)],
        }
    }

    fn fill(&mut self, r: Rect, ch: char, fg: Color, bg: Color) {
        for y in r.y..r.y.saturating_add(r.h).min(self.rows) {
            for x in r.x..r.x.saturating_add(r.w).min(self.cols) {
                self.put(x, y, ch, fg, bg);
            }
        }
    }

    fn put(&mut self, x: usize, y: usize, ch: char, fg: Color, bg: Color) {
        if x >= self.cols || y >= self.rows {
            return;
        }
        let ch = visible(ch);
        self.cells[y * self.cols + x] = Cell::new(ch, fg, bg);
    }

    fn text(&mut self, x: usize, y: usize, text: &str, fg: Color, bg: Color) -> usize {
        let mut at = x;
        for ch in text.chars() {
            if at >= self.cols {
                break;
            }
            self.put(at, y, ch, fg, bg);
            at += 1;
        }
        at
    }

    fn text_right(&mut self, right: usize, y: usize, text: &str, fg: Color, bg: Color) {
        let width = text.chars().count();
        let start = right.saturating_sub(width);
        self.text(start, y, text, fg, bg);
    }

    fn into_screen(self) -> Screen {
        Screen {
            cols: self.cols as u16,
            rows: self.rows as u16,
            cursor_x: 0,
            cursor_y: 0,
            cells: self.cells,
        }
    }
}

#[derive(Clone, Copy)]
struct Rect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

impl Rect {
    const fn new(x: usize, y: usize, w: usize, h: usize) -> Self {
        Self { x, y, w, h }
    }

    fn right(self) -> usize {
        self.x.saturating_add(self.w)
    }

    fn bottom(self) -> usize {
        self.y.saturating_add(self.h)
    }
}

/// One printable, single-column character. Anything else is `?`.
fn visible(ch: char) -> char {
    if ('\u{20}'..='\u{7e}').contains(&ch) {
        return ch;
    }
    match ch {
        '·' | '…' | '≈' | '°' | '–' | '—' | '•' | '’' | '‘' | '“' | '”' => ch,
        '█' | '▓' | '▒' | '░' | '▌' | '▐' | '▀' | '▄' | '▁' | '▂' | '▃' | '▅' | '▆' | '▇' | '▏'
        | '▕' => ch,
        '╭' | '╮' | '╰' | '╯' | '│' | '─' | '├' | '┤' | '┬' | '┴' | '┼' => ch,
        _ => '?',
    }
}

fn clip(text: &str, width: usize) -> String {
    if width == 0 {
        return String::new();
    }
    let mut out: String = text.chars().take(width).collect();
    if text.chars().count() > width && width >= 2 {
        out.pop();
        out.push('…');
    }
    out
}

// ---------------------------------------------------------------------------
// Cards

fn card(canvas: &mut Canvas, r: Rect, title: &str, legend: &[(String, Color)]) {
    if r.w < 2 || r.h < 2 {
        return;
    }
    canvas.fill(r, ' ', TEXT_MAIN, CARD);
    let top = r.y;
    let bottom = r.bottom() - 1;
    for x in r.x..r.right() {
        canvas.put(x, top, '─', BORDER, CARD);
        canvas.put(x, bottom, '─', BORDER, CARD);
    }
    for y in r.y..r.bottom() {
        canvas.put(r.x, y, '│', BORDER, CARD);
        canvas.put(r.right() - 1, y, '│', BORDER, CARD);
    }
    canvas.put(r.x, top, '╭', BORDER, CARD);
    canvas.put(r.right() - 1, top, '╮', BORDER, CARD);
    canvas.put(r.x, bottom, '╰', BORDER, CARD);
    canvas.put(r.right() - 1, bottom, '╯', BORDER, CARD);
    if !title.is_empty() && r.w > 4 {
        canvas.text(r.x + 1, top, "─ ", BORDER, CARD);
        canvas.text(r.x + 3, top, title, TEXT_MAIN, CARD);
        let end = r.x + 3 + title.chars().count();
        if end + 1 < r.right() - 1 {
            canvas.put(end, top, ' ', BORDER, CARD);
        }
    }
    let mut right = r.right().saturating_sub(2);
    let title_end = if title.is_empty() {
        r.x + 1
    } else {
        r.x + 3 + title.chars().count()
    };
    for (text, color) in legend.iter().rev() {
        let width = text.chars().count();
        if right < r.x + 4 + width || right.saturating_sub(width) <= title_end + 1 {
            break;
        }
        let start = right - width;
        canvas.text(start, top, text, *color, CARD);
        right = start.saturating_sub(1);
    }
}

fn bar(canvas: &mut Canvas, x: usize, y: usize, width: usize, pct: f32, fill: Color, bg: Color) {
    if width == 0 {
        return;
    }
    let pct = if pct.is_finite() {
        pct.clamp(0.0, 100.0)
    } else {
        0.0
    };
    let lit = ((pct / 100.0) * width as f32).round() as usize;
    for i in 0..width {
        let ch = if i < lit { '█' } else { '░' };
        let color = if i < lit { fill } else { BORDER };
        canvas.put(x + i, y, ch, color, bg);
    }
}

fn spark(
    canvas: &mut Canvas,
    x: usize,
    y: usize,
    width: usize,
    values: &[f32],
    max: f32,
    color: Color,
) {
    let start = values.len().saturating_sub(width);
    for (i, value) in values[start..].iter().enumerate() {
        let level = if max > 0.0 && value.is_finite() {
            (value / max).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let idx = (level * 8.0).round() as usize;
        canvas.put(x + i, y, EIGHTHS[idx.clamp(1, 8)], color, CARD);
    }
}

// ---------------------------------------------------------------------------
// Top strip

#[derive(Clone, Copy, PartialEq, Eq)]
struct Status {
    label: &'static str,
    fg: Color,
    bg: Color,
}

fn status(dash: Option<&DashState>, snap: Option<&WireSnapshot>) -> Status {
    if let Some(dash) = dash {
        return match dash.state.as_str() {
            "full_house" => Status {
                label: "FULL HOUSE",
                fg: Color::Rgb(0, 0, 0),
                bg: GOLD,
            },
            "crunching" | "streaming" => Status {
                label: "CRUNCHING",
                fg: TEXT_HI,
                bg: CRIMSON,
            },
            "starting" | "loading" => Status {
                label: "LOADING",
                fg: Color::Rgb(0, 0, 0),
                bg: AMBER,
            },
            "ai_down" | "no_llama" => Status {
                label: "AI DOWN",
                fg: Color::Rgb(0, 0, 0),
                bg: AMBER,
            },
            "no_data" => Status {
                label: "NO DATA",
                fg: TEXT_HI,
                bg: RED,
            },
            _ => Status {
                label: "READY",
                fg: Color::Rgb(0, 0, 0),
                bg: GREEN,
            },
        };
    }
    match snap.map(|snap| snap.ai.state) {
        Some(AiWire::Down) => Status {
            label: "AI DOWN",
            fg: Color::Rgb(0, 0, 0),
            bg: AMBER,
        },
        Some(AiWire::Idle | AiWire::Loaded) => Status {
            label: "READY",
            fg: Color::Rgb(0, 0, 0),
            bg: GREEN,
        },
        None => Status {
            label: "NO DATA",
            fg: TEXT_HI,
            bg: RED,
        },
    }
}

fn heat_pct(snap: Option<&WireSnapshot>) -> Option<f32> {
    snap.and_then(|snap| snap.host.thermal_pct)
}

fn draw_top(
    canvas: &mut Canvas,
    state: &Status,
    snap: Option<&WireSnapshot>,
    dash: Option<&DashState>,
    heat: Option<f32>,
) {
    let cols = canvas.cols;
    let y = 0;
    let host = dash
        .map(|dash| dash.host_name.trim())
        .filter(|name| !name.is_empty())
        .unwrap_or("HOST");
    let host = clip(host, 24);
    let version = format!("v{}", env!("CARGO_PKG_VERSION"));

    let mut left = Vec::new();
    left.push(Seg::new(host.clone(), TEXT_HI));
    left.push(Seg::new(version, TEXT_DIM));
    left.push(Seg::new(format!(" {} ", state.label), state.fg).on(state.bg));

    let counts = counts_line(snap, dash);
    let mut middle: Vec<Vec<Seg>> = Vec::new();
    if let Some(pct) = heat {
        let color = rgb_color(heat_readout_color(pct));
        middle.push(vec![
            Seg::new("HEAT ", TEXT_DIM),
            Seg::new(heat_bar(pct), color),
            Seg::new(format!(" {:.0}%", pct), color),
        ]);
    } else {
        middle.push(vec![Seg::new("HEAT --", TEXT_DIM)]);
    }
    if let Some(source) = snap.and_then(|snap| snap.host.thermal_source.as_deref()) {
        middle.push(vec![Seg::new(clip(source, 20), TEXT_MUTED)]);
    }
    if let Some(cool) = snap.and_then(|snap| snap.host.coolant_c) {
        let named_by_source = snap
            .and_then(|snap| snap.host.thermal_source.as_deref())
            .is_some_and(|source| source.to_ascii_uppercase().starts_with("COOL"));
        if !named_by_source {
            middle.push(vec![Seg::new(format!("COOL {cool:.1}C"), SKY)]);
        }
    }
    middle.push(vec![Seg::new(counts, TEXT_MUTED)]);

    let clock = dash
        .map(|dash| dash.clock.clone())
        .filter(|clock| !clock.is_empty())
        .unwrap_or_default();
    let uptime = dash
        .map(|dash| format!("up {}", fmt_uptime(dash.uptime_s)))
        .unwrap_or_default();
    let mut right_groups: Vec<Vec<Seg>> = Vec::new();
    if !clock.is_empty() {
        right_groups.push(vec![Seg::new(clock, TEXT_MUTED)]);
    }
    if !uptime.is_empty() {
        right_groups.push(vec![Seg::new(uptime, TEXT_DIM)]);
    }

    let left_width: usize =
        left.iter().map(Seg::width).sum::<usize>() + left.len().saturating_sub(1);
    let mut cursor = 0;
    for seg in &left {
        canvas.text(cursor, y, &seg.text, seg.fg, seg.bg);
        cursor += seg.text.chars().count() + 1;
    }
    let mut right_width = 0;
    for group in &right_groups {
        right_width += group_width(group) + 2;
    }
    let right_start = cols.saturating_sub(right_width.saturating_sub(2));
    let can_right = right_start > left_width + 2;
    let middle_end = if can_right {
        right_start.saturating_sub(1)
    } else {
        cols
    };
    let mut at = left_width.saturating_add(2);
    for group in &middle {
        let width = group_width(group);
        if at + width + 1 > middle_end {
            break;
        }
        let mut x = at;
        for seg in group {
            canvas.text(x, y, &seg.text, seg.fg, seg.bg);
            x += seg.text.chars().count();
        }
        at = x + 2;
    }
    if can_right {
        let mut at = right_start;
        for group in &right_groups {
            let width = group_width(group);
            if at + width > cols {
                break;
            }
            let mut x = at;
            for seg in group {
                canvas.text(x, y, &seg.text, seg.fg, seg.bg);
                x += seg.text.chars().count();
            }
            at = x + 2;
        }
    }
}

fn counts_line(snap: Option<&WireSnapshot>, dash: Option<&DashState>) -> String {
    let models = dash
        .map(|d| d.lanes.len())
        .or_else(|| snap.map(|s| s.ai.models.len()))
        .unwrap_or(0);
    let gpus = snap.map(|s| s.gpus.len()).unwrap_or(0);
    let (run, queue) = if let Some(dash) = dash {
        (dash.speed.running, dash.speed.queued)
    } else {
        snap.map(|s| {
            let run: u32 =
                s.ai.models
                    .iter()
                    .filter_map(|m| m.running)
                    .map(u32::from)
                    .sum();
            let queue: u32 =
                s.ai.models
                    .iter()
                    .filter_map(|m| m.queued)
                    .map(u32::from)
                    .sum();
            (run, queue)
        })
        .unwrap_or((0, 0))
    };
    let model_word = if models == 1 { "MODEL" } else { "MODELS" };
    let gpu_word = if gpus == 1 { "GPU" } else { "GPUS" };
    format!("{models} {model_word}  {gpus} {gpu_word}  {run} RUN  {queue} Q")
}

fn heat_bar(pct: f32) -> String {
    const CELLS: usize = 4;
    let lit = ((pct.clamp(0.0, 125.0) / 125.0) * CELLS as f32).round() as usize;
    let mut out = String::new();
    for i in 0..CELLS {
        out.push(if i < lit { '█' } else { '░' });
    }
    out
}

#[derive(Clone)]
struct Seg {
    text: String,
    fg: Color,
    bg: Color,
}

impl Seg {
    fn new(text: impl Into<String>, fg: Color) -> Self {
        Self {
            text: text.into(),
            fg,
            bg: PAGE,
        }
    }

    fn on(mut self, bg: Color) -> Self {
        self.bg = bg;
        self
    }

    fn width(&self) -> usize {
        self.text.chars().count()
    }
}

fn group_width(group: &[Seg]) -> usize {
    group.iter().map(Seg::width).sum::<usize>() + group.len().saturating_sub(1)
}

// ---------------------------------------------------------------------------
// Hero pillars

fn draw_hero(
    canvas: &mut Canvas,
    r: Rect,
    snap: Option<&WireSnapshot>,
    dash: Option<&DashState>,
    heat: Option<f32>,
    wide: bool,
) {
    if wide {
        // Three side-by-side pillars: SPEED 31%, EFFORT 31%, TEMPS 38%.
        let speed_w = (r.w * 31) / 100;
        let effort_w = (r.w * 31) / 100;
        let temps_w = r.w.saturating_sub(speed_w + effort_w + 2);
        if speed_w < 6 || effort_w < 6 || temps_w < 6 {
            return;
        }
        draw_speed(canvas, Rect::new(r.x, r.y, speed_w, r.h), snap, dash, true);
        draw_effort(
            canvas,
            Rect::new(r.x + speed_w + 1, r.y, effort_w, r.h),
            snap,
            dash,
            heat,
        );
        draw_temps(
            canvas,
            Rect::new(r.x + speed_w + effort_w + 2, r.y, temps_w, r.h),
            snap,
        );
        return;
    }
    // Narrow: SPEED and EFFORT side by side; TEMPS is drawn full width below.
    let width = r.w.saturating_sub(1) / 2;
    if width < 6 {
        return;
    }
    draw_speed(canvas, Rect::new(r.x, r.y, width, r.h), snap, dash, false);
    draw_effort(
        canvas,
        Rect::new(r.x + width + 1, r.y, r.w.saturating_sub(width + 1), r.h),
        snap,
        dash,
        heat,
    );
}

/// One pillar cell: label, value and the value's colour.
type PillarCell = (&'static str, String, Color);

/// Draw one label and its value inside `width` columns starting at `lx`.
///
/// The value is clipped to whatever is left of the cell, so a value can
/// never reach a neighbouring label or the card's right border.
fn pillar_row(
    canvas: &mut Canvas,
    y: usize,
    lx: usize,
    width: usize,
    label: &str,
    value: &str,
    color: Color,
) {
    let label = clip(label, width);
    let mut at = canvas.text(lx, y, &label, TEXT_DIM, CARD);
    at += 1;
    let room = width.saturating_sub(at.saturating_sub(lx));
    if room == 0 {
        return;
    }
    canvas.text(at, y, &clip(value, room), color, CARD);
}

/// Widest cell in a column, label plus one space plus value.
fn cell_need(cells: &[PillarCell]) -> usize {
    cells
        .iter()
        .map(|(label, value, _)| label.chars().count() + 1 + value.chars().count())
        .max()
        .unwrap_or(0)
}

/// Left and right cell widths for a two-column pillar, or `None` when the
/// card is too narrow and the rows must stack in one column.
fn pillar_split(content: usize, left_need: usize, right_need: usize) -> Option<(usize, usize)> {
    if left_need == 0 || right_need == 0 || left_need + 1 + right_need > content {
        return None;
    }
    let left_w = (content / 2)
        .saturating_sub(1)
        .max(left_need)
        .min(content - right_need - 1);
    Some((left_w, content - left_w - 1))
}

/// Draw a pillar's cells: two columns when they fit, else one column top to
/// bottom, never touching the right border (`content` excludes it). Returns
/// the first row below the cells.
fn draw_pillar_cells(
    canvas: &mut Canvas,
    r: Rect,
    y: usize,
    left: &[PillarCell],
    right: &[PillarCell],
) -> usize {
    let content = r.w.saturating_sub(3);
    let lx = r.x + 2;
    let last = r.bottom().saturating_sub(1);
    match pillar_split(content, cell_need(left), cell_need(right)) {
        Some((left_w, right_w)) => {
            let rx = lx + left_w + 1;
            for (offset, (label, value, color)) in left.iter().enumerate() {
                if y + offset >= last {
                    break;
                }
                pillar_row(canvas, y + offset, lx, left_w, label, value, *color);
            }
            for (offset, (label, value, color)) in right.iter().enumerate() {
                if y + offset >= last {
                    break;
                }
                pillar_row(canvas, y + offset, rx, right_w, label, value, *color);
            }
            (y + left.len().max(right.len())).min(last)
        }
        None => {
            // One column, but row-major: the right-hand metric of a row comes
            // before the next row's left-hand one, so a 2-row card keeps both
            // primary numbers.
            let mut stacked: Vec<PillarCell> = Vec::new();
            for index in 0..left.len().max(right.len()) {
                if let Some(cell) = left.get(index) {
                    stacked.push(cell.clone());
                }
                if let Some(cell) = right.get(index) {
                    stacked.push(cell.clone());
                }
            }
            let mut next = y;
            for (label, value, color) in &stacked {
                if next >= last {
                    break;
                }
                pillar_row(canvas, next, lx, content, label, value, *color);
                next += 1;
            }
            next
        }
    }
}

fn draw_speed(
    canvas: &mut Canvas,
    r: Rect,
    _snap: Option<&WireSnapshot>,
    dash: Option<&DashState>,
    wide: bool,
) {
    card(canvas, r, "SPEED", &[]);
    let speed = dash.map(|d| &d.speed);
    let write = speed.and_then(|s| s.write_tps);
    let read = speed.and_then(|s| s.read_tps);
    let running = speed.map(|s| s.running).unwrap_or(0);
    let queued = speed.map(|s| s.queued).unwrap_or(0);
    let ttft = speed.and_then(|s| s.ttft_ms);
    let itl = speed.and_then(|s| s.itl_p50_ms);
    let cache = dash.and_then(|d| d.yield_stats.cache_hit_pct);
    let scan = speed.and_then(|s| s.ctx_scanned_tps);
    let spec = speed.map(|s| s.spec_summary.as_str()).unwrap_or("");
    let content = r.w.saturating_sub(3);
    let y = r.y + 1;
    let last = r.bottom().saturating_sub(1);

    let streams = if queued > 0 {
        format!("{running}+{queued}q")
    } else {
        running.to_string()
    };
    let left: Vec<PillarCell> = vec![
        ("WRITE", fmt_tps(write), CRIMSON),
        ("STREAMS", streams, TEXT_MAIN),
        ("TTFT", fmt_ms(ttft), CYAN),
    ];
    let mut right: Vec<PillarCell> =
        vec![("READ", fmt_tps(read), SKY), ("CACHE", fmt_pct(cache), SKY)];
    // ITL when the engine reports it; SCAN takes its place otherwise.
    if itl.is_some() || !wide {
        right.push(("ITL", fmt_ms(itl), CYAN));
    } else {
        right.push(("SCAN", fmt_tps(scan), TEXT_MUTED));
    }
    let next = draw_pillar_cells(canvas, r, y, &left, &right);
    if !wide {
        return;
    }

    // Compact SESSION ledger (out / in / reqs, err in red), then SPEC /
    // SCAN when the fifth row fits.
    if let Some(stats) = dash.map(|d| &d.yield_stats) {
        if next < last {
            let prefix = format!(
                "SESSION {}/{}/{}",
                fmt_tokens(stats.session_out_tokens),
                fmt_tokens(stats.session_prompt_tokens),
                stats.session_req_ok
            );
            let err = stats.session_req_err;
            let suffix = if err > 0 {
                format!(" {err} ERR")
            } else {
                String::new()
            };
            let room = content.saturating_sub(suffix.chars().count());
            let at = canvas.text(r.x + 2, next, &clip(&prefix, room), TEXT_MUTED, CARD);
            if !suffix.is_empty() && at < r.x + r.w - 2 {
                canvas.text(
                    at,
                    next,
                    &clip(&suffix, (r.x + r.w - 2).saturating_sub(at)),
                    RED,
                    CARD,
                );
            }
        }
        if next + 1 < last {
            let mut at = r.x + 2;
            // SCAN only shares row 5 when ITL was reported; without it SPEC
            // owns the whole content width instead of half of it.
            let spec_room = if itl.is_some() { content / 2 } else { content };
            if !spec.is_empty() {
                let text = format!("SPEC {spec}");
                at = canvas.text(at, next + 1, &clip(&text, spec_room), TEXT_DIM, CARD) + 1;
            }
            if itl.is_some() {
                let text = format!("SCAN {}", fmt_tps(scan));
                let room = (r.x + r.w - 2).saturating_sub(at);
                if room > 5 {
                    canvas.text_right(
                        r.x + r.w - 2,
                        next + 1,
                        &clip(&text, room),
                        TEXT_MUTED,
                        CARD,
                    );
                }
            }
        }
    }
}

fn draw_effort(
    canvas: &mut Canvas,
    r: Rect,
    snap: Option<&WireSnapshot>,
    dash: Option<&DashState>,
    heat: Option<f32>,
) {
    let led = [("LED: THERMAL".to_string(), GOLD)];
    card(canvas, r, "EFFORT", &led);
    let host = snap.map(|snap| &snap.host);
    let thermal = heat;
    let load = host
        .and_then(|host| host.load_pct)
        .or_else(|| host.and_then(|host| host.effort_pct));
    let power = host.and_then(|host| host.gpu_w);
    let limit = host.and_then(|host| host.gpu_limit_w);
    let cool = host.and_then(|host| host.coolant_c);
    let content = r.w.saturating_sub(3);
    let y = r.y + 1;
    let last = r.bottom().saturating_sub(1);
    let left: Vec<PillarCell> = vec![(
        "THERMAL",
        fmt_pct(thermal),
        rgb_color(heat_readout_color(thermal.unwrap_or(0.0))),
    )];
    let right: Vec<PillarCell> = vec![("LOAD", fmt_pct(load), SKY)];
    let mut next = draw_pillar_cells(canvas, r, y, &left, &right);

    // POWER total and limit, with per-GPU watts when they fit.
    if next < last {
        let mut text = match (power, limit) {
            (Some(power), Some(limit)) => format!("POWER {power:.0}/{limit:.0}W"),
            (Some(power), None) => format!("POWER {power:.0}W"),
            _ => "POWER --".to_string(),
        };
        if let Some(snap) = snap {
            let mut parts = Vec::new();
            for gpu in &snap.gpus {
                if let Some(watts) = gpu.gpu_w {
                    let label = if gpu.label.is_empty() {
                        format!("G{}", gpu.index)
                    } else {
                        gpu.label.clone()
                    };
                    parts.push(format!("{label} {watts:.0}W"));
                }
            }
            let suffix = if parts.is_empty() {
                String::new()
            } else {
                format!(" ({})", parts.join(" "))
            };
            if text.chars().count() + suffix.chars().count() <= content {
                text.push_str(&suffix);
            }
        }
        canvas.text(r.x + 2, next, &clip(&text, content), AMBER, CARD);
        next += 1;
    }

    // Roofline / system-state callout, moved from the old YIELD card.
    if next < last {
        let callout = effort_callout(snap, dash);
        canvas.text(
            r.x + 2,
            next,
            &clip(&format!("• {callout}"), content),
            GOLD,
            CARD,
        );
        next += 1;
    }

    // Compact COOL / PEAK summary row.
    if next < last {
        let entries = snap.map(collect_all_temps).unwrap_or_default();
        let peak = entries
            .iter()
            .map(|entry| entry.celsius)
            .filter(|celsius| celsius.is_finite())
            .fold(f32::MIN, f32::max);
        let peak_strain = entries
            .iter()
            .filter(|entry| entry.celsius == peak)
            .map(|entry| entry.strain_pct)
            .fold(0.0f32, f32::max);
        let mut at = r.x + 2;
        let cool_text = match cool {
            Some(cool) if cool.is_finite() => format!("COOL {cool:.1}°  "),
            _ => format!("COOL {}  ", fmt_c(cool)),
        };
        at = canvas.text(at, next, &clip(&cool_text, content), TEXT_MUTED, CARD);
        let peak_text = if entries.is_empty() {
            "PEAK --".to_string()
        } else {
            format!("PEAK {peak:.0}°")
        };
        let room = (r.x + r.w - 2).saturating_sub(at);
        if room > 5 {
            let color = if entries.is_empty() {
                TEXT_DIM
            } else {
                strain_color(peak_strain)
            };
            canvas.text(at, next, &clip(&peak_text, room), color, CARD);
        }
    }
}

fn effort_callout(snap: Option<&WireSnapshot>, dash: Option<&DashState>) -> String {
    if let Some(dash) = dash {
        if matches!(dash.state.as_str(), "ai_down" | "no_llama") {
            return "AI DOWN".to_string();
        }
        if !dash.yield_stats.roofline.is_empty() {
            return dash.yield_stats.roofline.clone();
        }
        let idle = dash.speed.running == 0 && dash.lanes.iter().all(|lane| !lane.active);
        if idle && let Some(cool) = snap.and_then(|snap| snap.host.coolant_c) {
            return format!("IDLE - {cool:.1}C");
        }
    }
    "NO DATA".to_string()
}

/// TEMPS: every sensor from the shared collector, in an adaptive grid.
///
/// Columns are sized to their contents (label, one space, value) and filled
/// top-to-bottom, so a six-character `CPUTIN` still keeps its space at 102
/// columns while short labels stretch into the leftover width.
fn draw_temps(canvas: &mut Canvas, r: Rect, snap: Option<&WireSnapshot>) {
    let entries: Vec<TempEntry> = snap.map(collect_all_temps).unwrap_or_default();
    let peak = entries
        .iter()
        .map(|entry| entry.celsius)
        .filter(|celsius| celsius.is_finite())
        .fold(f32::MIN, f32::max);
    let peak_strain = entries
        .iter()
        .filter(|entry| entry.celsius == peak)
        .map(|entry| entry.strain_pct)
        .fold(0.0f32, f32::max);
    let note = if entries.is_empty() {
        "0 sensors".to_string()
    } else {
        format!("{} · max {peak:.0}°C", entries.len())
    };
    let note_color = if entries.is_empty() {
        TEXT_DIM
    } else {
        strain_color(peak_strain)
    };
    card(canvas, r, "TEMPS", &[(note, note_color)]);
    if entries.is_empty() {
        canvas.text(r.x + 2, r.y + 1, "NO SENSORS", TEXT_DIM, CARD);
        return;
    }
    let inner_h = r.h.saturating_sub(2);
    if r.w <= 2 || inner_h == 0 {
        return;
    }

    // Two columns of breathing room inside the card and a degree on every
    // reading are the clean case. Each is given up only where a tight pane
    // (102 columns and the like) leaves no other way to fit all sensors:
    // padding first, then the degree suffix.
    let mut chosen = None;
    for (pad, degrees) in [(2_usize, true), (2, false), (1, true), (1, false)] {
        let content = r.w.saturating_sub(pad * 2);
        if content == 0 {
            continue;
        }
        if let Some(grid) = TempsGrid::fitted(&entries, content, inner_h, degrees) {
            chosen = Some((pad, degrees, grid));
            break;
        }
    }
    let (pad, degrees, grid) = match chosen {
        Some(chosen) => chosen,
        // Too tight for every sensor at its natural width: clip into uniform
        // cells and say on the last row how many sensors were left out.
        None => (
            1,
            false,
            TempsGrid::squeezed(&entries, r.w.saturating_sub(2), inner_h, false),
        ),
    };
    let mut starts = Vec::with_capacity(grid.cols);
    let mut at = r.x + pad;
    for width in &grid.widths {
        starts.push(at);
        at += width + 1;
    }
    for (index, entry) in entries.iter().take(grid.shown).enumerate() {
        let col = index / grid.rows;
        let row = index % grid.rows;
        draw_temp_cell(
            canvas,
            starts[col],
            r.y + 1 + row,
            grid.widths[col],
            entry,
            degrees,
        );
    }
    if grid.truncated > 0 {
        let index = grid.shown;
        let col = index / grid.rows;
        let row = index % grid.rows;
        canvas.text(
            starts[col],
            r.y + 1 + row,
            &clip(&format!("+{}", grid.truncated), grid.widths[col]),
            TEXT_DIM,
            CARD,
        );
    }
}

/// One TEMPS grid: column widths, row count and how many sensors it shows.
struct TempsGrid {
    cols: usize,
    rows: usize,
    widths: Vec<usize>,
    shown: usize,
    truncated: usize,
}

impl TempsGrid {
    /// Lay `entries` out in `content` columns without clipping a label and
    /// without dropping a sensor; `None` when that does not fit.
    fn fitted(
        entries: &[TempEntry],
        content: usize,
        inner_h: usize,
        degrees: bool,
    ) -> Option<Self> {
        let count = entries.len();
        let rows = inner_h.min(count);
        if rows == 0 {
            return None;
        }
        // Nine columns is the tightest cell that holds a six-character label,
        // one space and a two-character reading. Fill the available height
        // with as few columns as that allows, then widen the cells with the
        // leftover.
        let max_cols = (content / 9).clamp(1, 8);
        let cols = count.div_ceil(rows);
        if cols > max_cols {
            return None;
        }
        let mut grid = Self::natural(entries, count, rows, cols, degrees);
        if grid.natural_width() > content {
            return None;
        }
        grid.spread(content);
        Some(grid)
    }

    /// The clipped fallback for a pane where no natural grid fits: uniform
    /// cells and one row reserved for a `+N` count.
    fn squeezed(entries: &[TempEntry], content: usize, inner_h: usize, degrees: bool) -> Self {
        let count = entries.len();
        let max_cols = (content / 9).clamp(1, 8);
        let mut rows = inner_h.min(count).max(1);
        let mut cols = count.div_ceil(rows);
        if cols > max_cols {
            cols = max_cols;
            rows = count.div_ceil(cols).min(rows);
        }
        let capacity = cols.saturating_mul(rows).max(1);
        let mut shown = count.min(capacity);
        let mut truncated = count - shown;
        if truncated > 0 {
            shown = capacity - 1;
            truncated = count - shown;
        }
        let mut grid = Self::natural(entries, shown, rows, cols, degrees);
        let gaps = cols.saturating_sub(1);
        if grid.natural_width() > content {
            let cell = (content.saturating_sub(gaps) / cols.max(1)).max(1);
            grid.widths = vec![cell; cols];
        } else {
            grid.spread(content);
        }
        grid.shown = shown;
        grid.truncated = truncated;
        grid
    }

    /// Natural width per column: label, one space, reading.
    fn natural(
        entries: &[TempEntry],
        shown: usize,
        rows: usize,
        cols: usize,
        degrees: bool,
    ) -> Self {
        let mut widths = vec![0_usize; cols];
        for (index, entry) in entries.iter().take(shown).enumerate() {
            let col = index / rows;
            if col >= cols {
                break;
            }
            let need = entry.label.chars().count() + 1 + temp_text(entry, degrees).chars().count();
            widths[col] = widths[col].max(need);
        }
        Self {
            cols,
            rows,
            widths,
            shown,
            truncated: 0,
        }
    }

    fn natural_width(&self) -> usize {
        self.widths.iter().sum::<usize>() + self.cols.saturating_sub(1)
    }

    /// Share the leftover columns evenly so short labels stretch.
    fn spread(&mut self, content: usize) {
        let cols = self.cols.max(1);
        let mut extra = content.saturating_sub(self.natural_width());
        for width in &mut self.widths {
            let add = extra / cols;
            *width += add;
            extra -= add;
        }
        for width in &mut self.widths {
            if extra == 0 {
                break;
            }
            *width += 1;
            extra -= 1;
        }
    }
}

fn draw_temp_cell(
    canvas: &mut Canvas,
    x: usize,
    y: usize,
    width: usize,
    entry: &TempEntry,
    degrees: bool,
) {
    let value = temp_text(entry, degrees);
    let value_w = value.chars().count();
    let color = strain_color(entry.strain_pct);
    if width <= value_w {
        canvas.text(x, y, &clip(&value, width), color, CARD);
        return;
    }
    let room = width - value_w - 1;
    let label = clip(&entry.label, room);
    canvas.text(x, y, &label, TEXT_DIM, CARD);
    canvas.text(x + width - value_w, y, &value, color, CARD);
}

/// Thermal-strain colour thresholds shared with `llama-screen`.
fn strain_color(strain: f32) -> Color {
    if strain >= 100.0 {
        RED
    } else if strain >= 75.0 {
        AMBER
    } else if strain >= 50.0 {
        MAGENTA
    } else {
        SKY
    }
}

fn temp_text(entry: &TempEntry, degrees: bool) -> String {
    let tenths = entry.show_tenths;
    match (tenths, degrees) {
        (true, true) => format!("{:.1}°", entry.celsius),
        (true, false) => format!("{:.1}", entry.celsius),
        (false, true) => format!("{:.0}°", entry.celsius),
        (false, false) => format!("{:.0}", entry.celsius),
    }
}

// ---------------------------------------------------------------------------
// Middle: MODELS and HARDWARE

fn draw_middle(
    canvas: &mut Canvas,
    r: Rect,
    snap: Option<&WireSnapshot>,
    dash: Option<&DashState>,
    wide: bool,
) {
    if wide {
        let left_w = (r.w * 56) / 100;
        let gap = 1;
        draw_models(canvas, Rect::new(r.x, r.y, left_w, r.h), dash, snap);
        draw_hardware(
            canvas,
            Rect::new(
                r.x + left_w + gap,
                r.y,
                r.w.saturating_sub(left_w + gap),
                r.h,
            ),
            snap,
        );
    } else {
        let needed = dash
            .map(|dash| dash.lanes.len() * 3 + 2)
            .unwrap_or(4)
            .clamp(4, 8);
        // A four-row MODELS card and a four-row HARDWARE card fit side by
        // side vertically at 80x24, where both GPUs must stay visible.
        let models_h = needed.min(r.h.saturating_sub(4)).max(3);
        draw_models(canvas, Rect::new(r.x, r.y, r.w, models_h), dash, snap);
        draw_hardware(
            canvas,
            Rect::new(r.x, r.y + models_h, r.w, r.h.saturating_sub(models_h)),
            snap,
        );
    }
}

fn draw_models(
    canvas: &mut Canvas,
    r: Rect,
    dash: Option<&DashState>,
    snap: Option<&WireSnapshot>,
) {
    let lanes: &[DashLane] = dash.map(|dash| dash.lanes.as_slice()).unwrap_or(&[]);
    let active = lanes.iter().filter(|lane| lane.active).count();
    let note = if lanes.is_empty() {
        match snap.filter(|snap| !snap.ai.models.is_empty()) {
            Some(snap) => format!("{} loaded", snap.ai.models.len()),
            None => String::new(),
        }
    } else {
        format!("{} loaded · {} active", lanes.len(), active)
    };
    card(canvas, r, "MODELS", &[(note, TEXT_DIM)]);
    if lanes.is_empty() {
        if let Some(snap) = snap.filter(|snap| !snap.ai.models.is_empty()) {
            draw_snapshot_models(canvas, r, snap);
        } else {
            canvas.text(r.x + 2, r.y + 1, "No models", TEXT_DIM, CARD);
        }
        return;
    }
    let ih = r.h.saturating_sub(2);
    let per_lane = if ih >= lanes.len() * 3 { 3 } else { 2 };
    let mut y = r.y + 1;
    for (index, lane) in lanes.iter().enumerate() {
        if y + per_lane > r.y + 1 + ih {
            break;
        }
        draw_lane(canvas, r, y, index, lane, per_lane);
        y += per_lane;
    }
}

/// Snapshot-only rows: the same names and numbers the dash lanes carry,
/// without the kinetic detail `dash.json` provides.
fn draw_snapshot_models(canvas: &mut Canvas, r: Rect, snap: &WireSnapshot) {
    let iw = r.w.saturating_sub(4);
    let mut y = r.y + 1;
    for (index, model) in snap.ai.models.iter().enumerate() {
        if y + 2 > r.bottom() - 1 {
            break;
        }
        let color = LANE_COLORS[index % LANE_COLORS.len()];
        canvas.put(r.x + 2, y, '•', color, CARD);
        let backend = model.backend.unwrap_or_default().short_name();
        let tags = format!("{backend} {}", state_word(model.state));
        let name_w = iw.saturating_sub(tags.chars().count() + 3);
        canvas.text(r.x + 4, y, &clip(&model.name, name_w), TEXT_MAIN, CARD);
        canvas.text_right(r.x + r.w - 2, y, &tags, TEXT_DIM, CARD);
        let kv = model.kv_fill.map(|fill| format!("{:.0}%", fill * 100.0));
        let slots = match (model.running, model.slots_total) {
            (Some(running), Some(total)) => format!("{running}/{total}"),
            _ => "--".to_string(),
        };
        let line = format!(
            "kv {}  slots {}  ctx {}",
            kv.unwrap_or_else(|| "--".to_string()),
            slots,
            model.slot_ctx.first().map(|row| row.used).unwrap_or(0)
        );
        canvas.text(
            r.x + 4,
            y + 1,
            &clip(&line, iw.saturating_sub(2)),
            TEXT_DIM,
            CARD,
        );
        y += 2;
    }
}

fn state_word(state: ModelState) -> &'static str {
    match state {
        ModelState::Ready => "ready",
        ModelState::Starting => "starting",
        ModelState::Stopping => "stopping",
        ModelState::Other => "other",
    }
}

fn draw_lane(canvas: &mut Canvas, r: Rect, y: usize, index: usize, lane: &DashLane, height: usize) {
    let iw = r.w.saturating_sub(4);
    let color = LANE_COLORS[index % LANE_COLORS.len()];
    let tags = lane_tags(lane);
    let tags_w = tags.chars().count();
    canvas.put(r.x + 2, y, '•', color, CARD);
    let name_w = iw.saturating_sub(tags_w + 3);
    let name = clip(&lane.name, name_w);
    canvas.text(
        r.x + 4,
        y,
        &name,
        if lane.active { TEXT_HI } else { TEXT_MAIN },
        CARD,
    );
    if tags_w > 0 && iw > tags_w + 4 {
        canvas.text_right(r.x + r.w - 2, y, &tags, TEXT_MUTED, CARD);
    }
    if height >= 2 {
        let rate = clip(&lane.rate_text, iw / 2);
        let rate_room = if rate.is_empty() {
            0
        } else {
            rate.chars().count() + 1
        };
        let specs = clip(&lane.specs, iw.saturating_sub(2 + rate_room));
        canvas.text(r.x + 4, y + 1, &specs, TEXT_DIM, CARD);
        if !rate.is_empty() {
            canvas.text_right(r.x + r.w - 2, y + 1, &rate, GREEN, CARD);
        }
    }
    if height >= 3 {
        if !lane.slots.is_empty() {
            let width = iw.saturating_sub(4).max(4);
            let mut x = r.x + 4;
            for slot in lane.slots.iter().take(2) {
                let label = clip(&slot.id, 3);
                x = canvas.text(x, y + 2, &label, TEXT_DIM, CARD) + 1;
                let room = (r.x + r.w - 2).saturating_sub(x + 8).max(3);
                let bar_w = room.min(width);
                let mut gx = x;
                gx = draw_mix_bar(
                    canvas,
                    gx,
                    y + 2,
                    bar_w,
                    [slot.cached_pct, slot.new_pct, slot.out_pct],
                    SUB,
                );
                let tail = format!(" {}", clip(&slot.ctx_text, 8));
                canvas.text(gx, y + 2, &tail, TEXT_DIM, SUB);
                x = gx + tail.chars().count() + 2;
                if x + 12 > r.x + r.w - 2 {
                    break;
                }
            }
        } else if !lane.cadence.is_empty() {
            let width = iw.saturating_sub(6);
            let values: Vec<f32> = lane.cadence.iter().map(|v| f32::from(*v)).collect();
            canvas.text(r.x + 4, y + 2, "PULSE", TEXT_DIM, CARD);
            spark(canvas, r.x + 11, y + 2, width, &values, 100.0, color);
        }
    }
}

fn lane_tags(lane: &DashLane) -> String {
    let mut parts = Vec::new();
    if !lane.engine.is_empty() {
        parts.push(lane.engine.to_uppercase());
    }
    if !lane.gpu_tag.is_empty() {
        parts.push(lane.gpu_tag.clone());
    }
    if let Some(gb) = lane.vram_gb {
        parts.push(format!("{gb:.1}G"));
    }
    parts.join(" ")
}

fn draw_mix_bar(
    canvas: &mut Canvas,
    x: usize,
    y: usize,
    width: usize,
    mix: [u8; 3],
    bg: Color,
) -> usize {
    let [cached, new, out] = mix;
    let total = u16::from(cached) + u16::from(new) + u16::from(out);
    let span = u16::try_from(width).unwrap_or(u16::MAX);
    let cached = (u16::from(cached) * span).checked_div(total);
    let new = (u16::from(new) * span).checked_div(total);
    let widths = match (cached, new) {
        (Some(cached), Some(new)) => [
            usize::from(cached),
            usize::from(new),
            width.saturating_sub(usize::from(cached + new)),
        ],
        _ => [0, 0, 0],
    };
    let colors = [SKY, AMBER, GREEN];
    let mut at = x;
    for (i, w) in widths.iter().enumerate() {
        for _ in 0..*w {
            canvas.put(at, y, '█', colors[i], bg);
            at += 1;
        }
    }
    at
}

fn draw_hardware(canvas: &mut Canvas, r: Rect, snap: Option<&WireSnapshot>) {
    let gpus = snap.map(|snap| snap.gpus.as_slice()).unwrap_or(&[]);
    let caps = gpu_caps(gpus);
    card(canvas, r, "HARDWARE", &[(caps, TEXT_DIM)]);
    if gpus.is_empty() {
        draw_host(canvas, r, r.y + 1, snap);
        return;
    }
    let ih = r.h.saturating_sub(2);
    let per_gpu = if ih >= gpus.len() * 4 + 2 {
        4
    } else if ih >= gpus.len() * 3 + 2 {
        3
    } else if ih >= gpus.len() * 2 {
        2
    } else {
        1
    };
    let mut y = r.y + 1;
    for gpu in gpus.iter().take(4) {
        if y + per_gpu > r.y + 1 + ih {
            break;
        }
        draw_gpu(canvas, r, y, gpu, per_gpu);
        y += per_gpu;
    }
    draw_host(canvas, r, y, snap);
}

fn gpu_caps(gpus: &[GpuWire]) -> String {
    let caps: Vec<String> = gpus
        .iter()
        .filter_map(|gpu| gpu.gpu_limit_w)
        .map(|w| format!("{w:.0}W"))
        .collect();
    if caps.is_empty() {
        String::new()
    } else {
        format!("CAPS {}", caps.join(" "))
    }
}

fn draw_gpu(canvas: &mut Canvas, r: Rect, y: usize, gpu: &GpuWire, height: usize) {
    let iw = r.w.saturating_sub(4);
    let label = if gpu.label.is_empty() {
        format!("GPU{}", gpu.index)
    } else if gpu.label.starts_with("GPU") {
        gpu.label.clone()
    } else {
        format!("GPU{} {}", gpu.index, gpu.label)
    };
    let cap = gpu
        .gpu_limit_w
        .map(|w| format!("{w:.0}W"))
        .unwrap_or_default();
    canvas.text(
        r.x + 2,
        y,
        &clip(&label, iw.saturating_sub(cap.len() + 2)),
        TEXT_HI,
        CARD,
    );
    if !cap.is_empty() {
        canvas.text_right(r.x + r.w - 2, y, &cap, AMBER, CARD);
    }
    let bw = if iw >= 46 {
        5
    } else if iw >= 30 {
        4
    } else {
        3
    };
    let temp = gpu.gpu_c.map(|c| format!("{c:.0}°")).unwrap_or_default();
    if height <= 1 {
        let mut at = canvas.text(
            r.x + 2,
            y,
            &clip(&label, iw.saturating_sub(10)),
            TEXT_HI,
            CARD,
        ) + 1;
        let inline = format!(
            "SM {} VR {} PW {}",
            fmt_pct(gpu.gpu_pct),
            fmt_pct(vram_pct(gpu)),
            fmt_pct(power_pct(gpu))
        );
        at = canvas.text(
            at,
            y,
            &clip(&inline, iw.saturating_sub(at - r.x - 2)),
            TEXT_MUTED,
            CARD,
        );
        let _ = at;
        return;
    }
    if !temp.is_empty() {
        canvas.text(
            r.x + 2 + label.chars().count().min(iw / 2) + 1,
            y,
            &temp,
            CYAN,
            CARD,
        );
    }
    let mut at = metric_bar(
        canvas,
        r.x + 2,
        y + 1,
        "SM",
        gpu.gpu_pct,
        BarStyle {
            width: bw,
            color: SKY,
        },
        r.x + r.w - 2,
    );
    if at < r.x + r.w - 2 {
        at = metric_bar(
            canvas,
            at,
            y + 1,
            "VRAM",
            vram_pct(gpu),
            BarStyle {
                width: bw,
                color: CYAN,
            },
            r.x + r.w - 2,
        );
    }
    if at < r.x + r.w - 2 {
        metric_bar(
            canvas,
            at,
            y + 1,
            "PWR",
            power_pct(gpu),
            BarStyle {
                width: bw,
                color: AMBER,
            },
            r.x + r.w - 2,
        );
    }
    if height >= 3 {
        let clocks = format!("{} MHz", gpu.sm_mhz.unwrap_or(0));
        canvas.text(r.x + 2, y + 2, &clip(&clocks, iw / 2), TEXT_DIM, CARD);
        let fan = gpu
            .fan_pct
            .map(|pct| format!("FAN {pct}%"))
            .unwrap_or_default();
        if !fan.is_empty() {
            canvas.text_right(r.x + r.w - 2, y + 2, &fan, TEXT_DIM, CARD);
        }
    }
    if height >= 4 {
        let mem = format!(
            "{} / {}",
            fmt_gb(gpu.vram_used_bytes),
            fmt_gb(gpu.vram_total_bytes)
        );
        canvas.text(r.x + 2, y + 3, &clip(&mem, iw), TEXT_MUTED, CARD);
    }
}

/// Bar geometry and colour for one metric row segment.
struct BarStyle {
    width: usize,
    color: Color,
}

fn metric_bar(
    canvas: &mut Canvas,
    x: usize,
    y: usize,
    label: &str,
    pct: Option<f32>,
    style: BarStyle,
    right_limit: usize,
) -> usize {
    let need = label.chars().count() + 1 + style.width + 4;
    if x + need > right_limit {
        return x;
    }
    let mut at = canvas.text(x, y, label, TEXT_DIM, CARD) + 1;
    bar(
        canvas,
        at,
        y,
        style.width,
        pct.unwrap_or(0.0),
        style.color,
        CARD,
    );
    at += style.width;
    let text = fmt_pct(pct);
    at += 1;
    canvas.text(at, y, &text, TEXT_MAIN, CARD);
    at + text.chars().count() + 1
}

fn vram_pct(gpu: &GpuWire) -> Option<f32> {
    match (gpu.vram_used_bytes, gpu.vram_total_bytes) {
        (Some(used), Some(total)) if total > 0 => Some((used as f64 / total as f64 * 100.0) as f32),
        _ => None,
    }
}

fn power_pct(gpu: &GpuWire) -> Option<f32> {
    match (gpu.gpu_w, gpu.gpu_limit_w) {
        (Some(w), Some(limit)) if limit > 0.0 => Some(w / limit * 100.0),
        _ => None,
    }
}

fn draw_host(canvas: &mut Canvas, r: Rect, mut y: usize, snap: Option<&WireSnapshot>) {
    let Some(snap) = snap else {
        canvas.text(r.x + 2, y, "NO DATA", TEXT_DIM, CARD);
        return;
    };
    let host = &snap.host;
    let iw = r.w.saturating_sub(4);
    let limit = r.y + r.h.saturating_sub(1);
    if y >= limit {
        return;
    }
    let line = format!(
        "CPU {}  RAM {}  I/O {}",
        fmt_pct(host.cpu_pct),
        fmt_pct(host.mem_pct),
        fmt_pct(host.io_psi_pct)
    );
    canvas.text(r.x + 2, y, &clip(&line, iw), TEXT_MUTED, CARD);
    y += 1;
    if y >= limit {
        return;
    }
    let line = format!(
        "VRAM {}  NET {}/{}",
        fmt_pair(host.vram_used_bytes, host.vram_total_bytes),
        fmt_bps(host.net_rx_bps),
        fmt_bps(host.net_tx_bps)
    );
    canvas.text(r.x + 2, y, &clip(&line, iw), TEXT_MUTED, CARD);
    y += 1;
    if y >= limit {
        return;
    }
    let fans: Vec<String> = snap
        .fan_rows
        .iter()
        .filter_map(|fan| fan.rpm)
        .take(4)
        .map(|rpm| rpm.to_string())
        .collect();
    if !fans.is_empty() {
        let line = format!("FANS {}", fans.join(" "));
        canvas.text(r.x + 2, y, &clip(&line, iw), TEXT_DIM, CARD);
    }
}

// ---------------------------------------------------------------------------
// Timeline

fn draw_timeline(canvas: &mut Canvas, r: Rect, dash: Option<&DashState>) {
    let legend = vec![
        ("WRITE".to_string(), CRIMSON),
        ("READ".to_string(), CYAN),
        ("HEAT".to_string(), GOLD),
    ];
    card(canvas, r, "TIMELINE", &legend);
    let Some(dash) = dash.filter(|dash| !dash.timeline.is_empty()) else {
        canvas.text(r.x + 2, r.y + 1, "NO DATA", TEXT_DIM, CARD);
        return;
    };
    let points = &dash.timeline;
    // The removed YIELD strip leaves one more row for the WRITE/READ bars.
    let span = r.h.saturating_sub(5);
    let up = span.div_ceil(2).max(1);
    let down = span.saturating_sub(up).max(1);
    let chart_w = r.w.saturating_sub(2);
    let x0 = r.x + 1;
    let y0 = r.y + 1;
    let base_y = y0 + up;
    canvas.fill(
        Rect::new(x0, y0, chart_w, up + 1 + down),
        ' ',
        TEXT_MAIN,
        SUB,
    );
    let max_write = max_of(points.iter().map(|p| p.write_tps))
        .max(dash.speed.write_ceiling)
        .max(1.0);
    let max_read = max_of(points.iter().map(|p| p.read_tps))
        .max(dash.speed.read_ceiling)
        .max(1.0);
    let start = points.len().saturating_sub(chart_w);
    for (col, point) in points[start..].iter().enumerate() {
        let draw_up = |canvas: &mut Canvas, level: f32, color: Color| {
            let eighths = (level.clamp(0.0, 1.0) * up as f32 * 8.0).round() as i32;
            for d in 1..=up {
                let e = (eighths - ((d as i32 - 1) * 8)).clamp(0, 8) as usize;
                let row = base_y.saturating_sub(d);
                canvas.put(x0 + col, row, EIGHTHS[e], color, SUB);
            }
        };
        draw_up(canvas, point.write_tps / max_write, CRIMSON);
        let eighths =
            ((point.read_tps / max_read).clamp(0.0, 1.0) * down as f32 * 8.0).round() as i32;
        for d in 1..=down {
            let e = (eighths - ((d as i32 - 1) * 8)).clamp(0, 8) as usize;
            canvas.put(x0 + col, base_y + d, EIGHTHS[e], CYAN, SUB);
        }
    }
    for x in x0..x0 + chart_w {
        canvas.put(x, base_y, '─', BORDER, SUB);
    }
    let markers_y = base_y + down + 1;
    let now = chart_w.saturating_sub(3);
    canvas.text(x0 + now, markers_y, "now", TEXT_DIM, CARD);
    for minute in 1..=5 {
        let offset = minute * 30;
        if offset + 4 >= chart_w {
            break;
        }
        let x = chart_w.saturating_sub(offset + 4);
        canvas.text(x0 + x, markers_y, &format!("-{minute}m"), TEXT_DIM, CARD);
    }
    let heat_y = markers_y + 1;
    if heat_y < r.bottom() - 1 {
        let heat: Vec<f32> = points.iter().map(|p| p.thermal_pct).collect();
        canvas.text(r.x + 1, heat_y, "HEAT", TEXT_DIM, CARD);
        let heat_w = chart_w.saturating_sub(6);
        let start = heat.len().saturating_sub(heat_w);
        for (i, value) in heat[start..].iter().enumerate() {
            let color = rgb_color(heat_readout_color(*value));
            let idx = ((value.clamp(0.0, 125.0) / 125.0) * 8.0).round() as usize;
            canvas.put(r.x + 7 + i, heat_y, EIGHTHS[idx.min(8)], color, CARD);
        }
    }
}

fn max_of(values: impl Iterator<Item = f32>) -> f32 {
    values.filter(|value| value.is_finite()).fold(0.0, f32::max)
}

// ---------------------------------------------------------------------------
// Recent

fn draw_recent(canvas: &mut Canvas, r: Rect, dash: Option<&DashState>) {
    let legend = vec![
        ("cache".to_string(), SKY),
        ("new".to_string(), AMBER),
        ("out".to_string(), GREEN),
    ];
    card(canvas, r, "RECENT", &legend);
    let Some(dash) = dash.filter(|dash| !dash.recent.is_empty()) else {
        canvas.text(r.x + 2, r.y + 1, "No data", TEXT_DIM, CARD);
        return;
    };
    let iw = r.w.saturating_sub(2);
    let cols = recent_columns(iw);
    let header_y = r.y + 1;
    let mut x = r.x + 1;
    for (name, width) in &cols {
        canvas.text(x, header_y, &clip(name, *width), TEXT_DIM, CARD);
        x += width + 1;
    }
    let rows = r.h.saturating_sub(3);
    let last = r.bottom().saturating_sub(1);
    for (y, row) in (header_y + 1..last).zip(dash.recent.iter().take(rows)) {
        draw_recent_row(canvas, r, &cols, y, row);
    }
}

fn recent_columns(width: usize) -> Vec<(&'static str, usize)> {
    // Always: ID, TIME, STATE and a flexible MODEL. Optional columns appear
    // in v0.9.1 order as the pane widens; when the fixed part crowds MODEL,
    // the lowest-priority optionals drop first.
    let specs: [(&str, usize, usize); 11] = [
        ("ID", 5, 0),
        ("TIME", 8, 0),
        ("MODEL", 0, 0),
        ("STATE", 5, 0),
        ("PROMPT", 7, 84),
        ("CACHE", 6, 100),
        ("NEW", 5, 92),
        ("OUT", 5, 58),
        ("t/s", 6, 66),
        ("DUR", 6, 108),
        ("MIX", 6, 74),
    ];
    let mut included: Vec<(&'static str, usize, usize)> = specs
        .into_iter()
        .filter(|(_, _, threshold)| width >= *threshold)
        .collect();
    loop {
        let fixed: usize = included
            .iter()
            .filter(|(name, _, _)| *name != "MODEL")
            .map(|(_, w, _)| w + 1)
            .sum();
        let model = width.saturating_sub(fixed + 1);
        if model >= 8 {
            break;
        }
        let Some((index, _)) = included
            .iter()
            .enumerate()
            .filter(|(_, (name, _, _))| *name != "MODEL")
            .max_by_key(|(_, (_, _, threshold))| *threshold)
        else {
            break;
        };
        included.remove(index);
    }
    let fixed: usize = included
        .iter()
        .filter(|(name, _, _)| *name != "MODEL")
        .map(|(_, w, _)| w + 1)
        .sum();
    let model = width.saturating_sub(fixed + 1).max(8);
    included
        .into_iter()
        .map(|(name, w, _)| {
            if name == "MODEL" {
                (name, model)
            } else {
                (name, w)
            }
        })
        .collect()
}

fn draw_recent_row(
    canvas: &mut Canvas,
    r: Rect,
    cols: &[(&str, usize)],
    y: usize,
    row: &DashRecentRow,
) {
    let mut x = r.x + 1;
    for (name, width) in cols {
        let (text, color) = match *name {
            "ID" => (row.id.to_string(), TEXT_MUTED),
            "TIME" => (row.time.clone(), TEXT_DIM),
            "MODEL" => (row.model.clone(), TEXT_MAIN),
            "STATE" => (
                row.state.clone(),
                if row.err {
                    RED
                } else if row.live {
                    GOLD
                } else {
                    GREEN
                },
            ),
            "PROMPT" => (fmt_tokens(row.prompt_tok), TEXT_MUTED),
            "CACHE" => (fmt_tokens(row.cached_tok), SKY),
            "NEW" => (fmt_tokens(row.new_tok), AMBER),
            "OUT" => (fmt_tokens(row.output_tok), GREEN),
            "t/s" => (
                match row.write_tps {
                    Some(rate) => format!(
                        "{}{}",
                        if row.write_approx { "~" } else { "" },
                        fmt_tps(Some(rate))
                    ),
                    None => "--".to_string(),
                },
                CRIMSON,
            ),
            "DUR" => (row.dur.clone(), TEXT_DIM),
            _ => (String::new(), TEXT_DIM),
        };
        if *name == "MIX" {
            draw_mix_bar(
                canvas,
                x,
                y,
                width.saturating_sub(1),
                [
                    u8::try_from(pct_u8(row.cached_tok, row.prompt_tok)).unwrap_or(0),
                    u8::try_from(pct_u8(row.new_tok, row.prompt_tok)).unwrap_or(0),
                    u8::try_from(pct_u8(row.output_tok, row.prompt_tok.max(row.output_tok)))
                        .unwrap_or(0),
                ],
                CARD,
            );
        } else {
            let text = clip(&text, *width);
            canvas.text(x, y, &text, color, CARD);
        }
        x += width + 1;
    }
}

fn pct_u8(part: u64, whole: u64) -> u64 {
    part.saturating_mul(100).checked_div(whole).unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Footer

fn draw_footer(
    canvas: &mut Canvas,
    y: usize,
    snap: Option<&WireSnapshot>,
    dash: Option<&DashState>,
    heat: Option<f32>,
    _state: &Status,
) {
    let cols = canvas.cols;
    let left = if let Some(snap) = snap {
        let age = crate::dash_src::snapshot_stale_secs(snap, crate::gridsrc::now_unix_ms());
        match age {
            Some(secs) => format!("stale {secs}s"),
            None => source_health(snap),
        }
    } else {
        "No snapshot".to_string()
    };
    let left_color =
        if left.starts_with("stale") || left.starts_with("No ") || left.contains("down") {
            AMBER
        } else {
            GREEN
        };
    canvas.text(
        0,
        y,
        &clip(&left, cols.saturating_sub(10)),
        left_color,
        PAGE,
    );

    let seq = dash
        .map(|dash| dash.seq)
        .or_else(|| snap.map(|snap| snap.seq))
        .unwrap_or(0);
    let errs = dash
        .map(|dash| dash.health_errors)
        .or_else(|| {
            snap.and_then(|snap| {
                snap.sources.map(|s| {
                    s.entries()
                        .iter()
                        .filter(|(_, src)| src.is_some_and(|src| !src.up))
                        .count() as u64
                })
            })
        })
        .unwrap_or(0);
    let source = snap
        .and_then(|snap| snap.host.thermal_source.as_deref())
        .unwrap_or("--");
    let led = format!(
        "LED {} {} | #{seq} | err {errs}",
        heat.map(|pct| format!("{pct:.0}%"))
            .unwrap_or_else(|| "--".to_string()),
        clip(source, 16)
    );
    let width = led.chars().count();
    if cols > width + 2 {
        canvas.text_right(cols, y, &led, TEXT_DIM, PAGE);
    } else {
        let short = format!("#{seq} err {errs}");
        let short_w = short.chars().count();
        if short_w + 1 < cols {
            let start = cols - short_w;
            // Clear only the gap before the short text: the drawn status on
            // the left may run into it, the text itself must stay.
            if left.chars().count().min(cols.saturating_sub(10)) >= start {
                canvas.put(start - 1, y, ' ', TEXT_DIM, PAGE);
            }
            canvas.text_right(cols, y, &short, TEXT_DIM, PAGE);
        }
    }
}

fn source_health(snap: &WireSnapshot) -> String {
    let Some(sources) = snap.sources else {
        return "SRC --".to_string();
    };
    let down: Vec<&str> = sources
        .entries()
        .iter()
        .filter_map(|(name, src)| match src {
            Some(src) if !src.up => Some(*name),
            _ => None,
        })
        .collect();
    if down.is_empty() {
        let total = sources
            .entries()
            .iter()
            .filter(|(_, src)| src.is_some())
            .count();
        format!("SRC {total}/8 ok")
    } else {
        format!("SRC down: {}", down.join(" "))
    }
}

// ---------------------------------------------------------------------------
// Tiny fallback

fn tiny(cols: u16, rows: u16, snap: Option<&WireSnapshot>, dash: Option<&DashState>) -> Screen {
    let mut canvas = Canvas::new(cols, rows);
    if snap.is_none() && dash.is_none() {
        canvas.text(0, 0, "NO DATA", TEXT_HI, PAGE);
        return canvas.into_screen();
    }
    let state = status(dash, snap);
    let host = dash
        .map(|dash| dash.host_name.trim())
        .filter(|name| !name.is_empty())
        .unwrap_or("HOST");
    canvas.text(
        0,
        0,
        &clip(&format!("{host} {}", state.label), cols.into()),
        state.fg,
        state.bg,
    );
    if rows > 1 {
        let speed = dash.map(|d| &d.speed);
        let write = fmt_tps(speed.and_then(|s| s.write_tps));
        let read = fmt_tps(speed.and_then(|s| s.read_tps));
        canvas.text(
            0,
            1,
            &clip(&format!("W {write} R {read}"), cols.into()),
            TEXT_MAIN,
            PAGE,
        );
    }
    if rows > 2 {
        let heat = heat_pct(snap);
        let load = snap.and_then(|snap| snap.host.load_pct);
        canvas.text(
            0,
            2,
            &clip(
                &format!("TH {} LD {}", fmt_pct(heat), fmt_pct(load)),
                cols.into(),
            ),
            GOLD,
            PAGE,
        );
    }
    if rows > 3 {
        let models = dash
            .map(|d| d.lanes.len())
            .or_else(|| snap.map(|s| s.ai.models.len()))
            .unwrap_or(0);
        let gpus = snap.map(|s| s.gpus.len()).unwrap_or(0);
        canvas.text(
            0,
            3,
            &clip(&format!("M {models} G {gpus}"), cols.into()),
            TEXT_MUTED,
            PAGE,
        );
    }
    canvas.into_screen()
}

// ---------------------------------------------------------------------------
// Numbers

fn fmt_tps(value: Option<f32>) -> String {
    match value {
        Some(value) if value.is_finite() => {
            let value = value.max(0.0);
            if value >= 1_000_000.0 {
                format!("{:.1}M", value / 1_000_000.0)
            } else if value >= 10_000.0 {
                format!("{:.0}k", value / 1_000.0)
            } else if value >= 1_000.0 {
                format!("{:.1}k", value / 1_000.0)
            } else if value >= 100.0 {
                format!("{value:.0}")
            } else {
                format!("{value:.1}")
            }
        }
        _ => "--".to_string(),
    }
}

fn fmt_ms(value: Option<f32>) -> String {
    match value {
        Some(value) if value.is_finite() => {
            if value >= 1000.0 {
                format!("{:.1}s", value / 1000.0)
            } else {
                format!("{value:.0}ms")
            }
        }
        _ => "--".to_string(),
    }
}

fn fmt_pct(value: Option<f32>) -> String {
    match value {
        Some(value) if value.is_finite() => format!("{value:.0}%"),
        _ => "--".to_string(),
    }
}

fn fmt_c(value: Option<f32>) -> String {
    match value {
        Some(value) if value.is_finite() => format!("{value:.0}°"),
        _ => "--".to_string(),
    }
}

fn fmt_gb(bytes: Option<u64>) -> String {
    match bytes {
        Some(bytes) => format!("{:.1}G", bytes as f64 / 1_073_741_824.0),
        None => "--".to_string(),
    }
}

fn fmt_pair(used: Option<u64>, total: Option<u64>) -> String {
    match (used, total) {
        (Some(used), Some(total)) => format!(
            "{:.0}/{:.0}G",
            used as f64 / 1_073_741_824.0,
            total as f64 / 1_073_741_824.0
        ),
        _ => "--".to_string(),
    }
}

fn fmt_bps(value: Option<f32>) -> String {
    match value {
        Some(value) if value.is_finite() => {
            let value = value.max(0.0);
            if value >= 1_000_000.0 {
                format!("{:.1}M", value / 1_000_000.0)
            } else if value >= 1_000.0 {
                format!("{:.1}k", value / 1_000.0)
            } else {
                format!("{value:.0}")
            }
        }
        _ => "--".to_string(),
    }
}

fn fmt_tokens(value: u64) -> String {
    if value >= 1_000_000 {
        format!("{:.1}M", value as f64 / 1_000_000.0)
    } else if value >= 10_000 {
        format!("{:.0}k", value as f64 / 1_000.0)
    } else if value >= 1_000 {
        format!("{:.1}k", value as f64 / 1_000.0)
    } else {
        value.to_string()
    }
}

fn fmt_uptime(seconds: u64) -> String {
    if seconds >= 86_400 {
        format!("{}d", seconds / 86_400)
    } else if seconds >= 3_600 {
        format!("{}h", seconds / 3_600)
    } else if seconds >= 60 {
        format!("{}m", seconds / 60)
    } else {
        format!("{seconds}s")
    }
}

// ---------------------------------------------------------------------------
// Contrast (WCAG >= 4.5:1 on the page)

fn srgb_linear(v: u8) -> f32 {
    let c = f32::from(v) / 255.0;
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn relative_luminance(c: Rgb) -> f32 {
    0.2126 * srgb_linear(c.r) + 0.7152 * srgb_linear(c.g) + 0.0722 * srgb_linear(c.b)
}

fn contrast_ratio(a: Rgb, b: Rgb) -> f32 {
    let la = relative_luminance(a);
    let lb = relative_luminance(b);
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

fn blend_toward_white(c: Rgb, t: f32) -> Rgb {
    let lift = |v: u8| (f32::from(v) + (255.0 - f32::from(v)) * t).round() as u8;
    Rgb {
        r: lift(c.r),
        g: lift(c.g),
        b: lift(c.b),
    }
}

/// Legible heat readout: the physical ramp lifted toward white just enough
/// to hold WCAG 4.5:1 on the page, continuous across 0..=125.
pub fn heat_readout_color(pct: f32) -> Rgb {
    let page = Rgb {
        r: 0x05,
        g: 0x06,
        b: 0x0B,
    };
    let c = act_color(pct);
    if contrast_ratio(c, page) >= 4.5 {
        return c;
    }
    let (mut lo, mut hi) = (0.0f32, 1.0f32);
    for _ in 0..16 {
        let mid = 0.5 * (lo + hi);
        if contrast_ratio(blend_toward_white(c, mid), page) >= 4.5 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    blend_toward_white(c, hi)
}

fn rgb_color(c: Rgb) -> Color {
    Color::Rgb(c.r, c.g, c.b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heat_readout_holds_four_and_a_half_ratio_everywhere() {
        let page = Rgb {
            r: 0x05,
            g: 0x06,
            b: 0x0B,
        };
        let mut worst = f32::MAX;
        for step in 0..=1250 {
            let pct = step as f32 / 10.0;
            let ratio = contrast_ratio(heat_readout_color(pct), page);
            worst = worst.min(ratio);
            assert!(ratio >= 4.5, "{pct}% dropped to {ratio:.2}:1");
        }
        assert!(worst >= 4.5);
    }

    /// A pillar value stops at its column: the clip is the last line of
    /// defence against a value reaching a label or the card's border.
    #[test]
    fn pillar_row_clips_the_value_to_its_column() {
        let mut canvas = Canvas::new(12, 3);
        canvas.fill(Rect::new(0, 0, 12, 3), '.', TEXT_MAIN, PAGE);
        pillar_row(&mut canvas, 1, 2, 6, "READ", "480k", SKY);
        pillar_row(&mut canvas, 2, 2, 8, "READ", "480k", SKY);
        let row = |y: usize| -> String { (0..12).map(|x| canvas.cells[y * 12 + x].ch).collect() };
        assert_eq!(row(1), "..READ.4....", "one column of room");
        assert_eq!(
            row(2),
            "..READ.48…..",
            "three columns clip with an ellipsis"
        );
    }

    #[test]
    fn visible_keeps_single_width_glyphs_only() {
        for ch in "abc XYZ 0123 ·…≈°–—•╭╮╰╯│─█▓▒░▁▂▃▄▅▆▇".chars()
        {
            assert_eq!(visible(ch), ch, "{ch:?}");
        }
        for ch in ['\u{1b}', '\u{1100}', '\u{1f600}', '\u{4e00}'] {
            assert_eq!(visible(ch), '?', "{ch:?}");
        }
    }
}
