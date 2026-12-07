//! Watcher TOML (`watch.toml`).
//!
//! Service code takes [`ValidWatchConfig`] from [`Config::load_validated`].
//! That newtype's field is private, so an unchecked [`Config`] cannot be
//! passed off as validated. `nproc` is supplied by the caller; this module
//! does not read the host.

use std::collections::BTreeMap;
use std::net::IpAddr;
use std::path::{Path, PathBuf};

use llama_core::backend::Backend;
pub use llama_core::palette::Palette;
use serde::Deserialize;
use thiserror::Error;

/// Failure reading or parsing a watcher config file.
#[derive(Debug, Error)]
pub enum ConfigError {
    /// The path could not be read.
    #[error("failed to read config {path}: {source}")]
    Read {
        /// Path passed to [`Config::load`].
        path: PathBuf,
        /// Filesystem error.
        #[source]
        source: std::io::Error,
    },
    /// TOML at `path` did not match the watcher schema.
    ///
    /// [`ParseSummary`] is the error kind and line number. The parser's own
    /// message quotes the file, so that text is not stored.
    #[error("failed to parse config {path}: {summary}")]
    Parse {
        /// Path passed to [`Config::load`].
        path: PathBuf,
        /// Kind and line number. No file text.
        summary: ParseSummary,
    },
    /// A file that parsed but failed [`Config::validate`].
    #[error("invalid config {path}: {source}")]
    Invalid {
        /// Path passed to [`Config::load_validated`].
        path: PathBuf,
        /// The limit that failed.
        #[source]
        source: InvalidWatchConfig,
    },
}

/// Where a watcher config failed to parse, without any file text.
#[derive(Debug)]
pub struct ParseSummary {
    line: Option<u32>,
}

impl ParseSummary {
    fn at(line: u32) -> Self {
        Self { line: Some(line) }
    }

    fn unknown() -> Self {
        Self { line: None }
    }
}

impl std::fmt::Display for ParseSummary {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.line {
            Some(line) => write!(formatter, "parse error at line {line}"),
            None => formatter.write_str("parse error"),
        }
    }
}

fn parse_summary(text: &str, source: &toml::de::Error) -> ParseSummary {
    match source.span() {
        Some(span) => ParseSummary::at(line_number(text, span.start)),
        None => ParseSummary::unknown(),
    }
}

fn line_number(text: &str, byte: usize) -> u32 {
    let end = floor_char_boundary(text, byte.min(text.len()));
    let lines = text[..end].bytes().filter(|byte| *byte == b'\n').count();
    u32::try_from(lines.saturating_add(1)).unwrap_or(u32::MAX)
}

fn floor_char_boundary(text: &str, byte: usize) -> usize {
    let mut index = byte.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

/// A parsed value that breaks a limit enforced by [`Config::validate`].
#[derive(Debug, Error, PartialEq)]
pub enum InvalidWatchConfig {
    /// `collector.tick_s` is outside 0.05..=1.0.
    #[error("collector.tick_s {tick_s} is outside 0.05..=1.0")]
    TickS {
        /// Offending value.
        tick_s: f64,
    },
    /// `collector.cpu_window_s` is outside `tick_s`..=5.0.
    #[error("collector.cpu_window_s {cpu_window_s} is outside tick_s ({tick_s})..=5.0")]
    CpuWindow {
        /// Offending window.
        cpu_window_s: f64,
        /// Tick it was compared with.
        tick_s: f64,
    },
    /// `collector.cpu_top_k` is outside 1..=nproc.
    #[error("collector.cpu_top_k {cpu_top_k} is outside 1..={nproc}")]
    CpuTopK {
        /// Offending count.
        cpu_top_k: u32,
        /// Caller-supplied logical CPU count.
        nproc: u32,
    },
    /// `llama.url` is not an `http://` loopback IP literal, or it has a path.
    #[error("llama.url {url:?}: {reason}")]
    LlamaUrl {
        /// Offending URL.
        url: String,
        /// Why it was rejected. A path, query, or fragment uses `no path allowed`.
        reason: &'static str,
    },
    /// A `*_timeout_s` is not strictly positive and strictly less than its interval.
    #[error(
        "llama.{field}_timeout_s {timeout_s} must be > 0 and < {field}_interval_s {interval_s}"
    )]
    Timeout {
        /// `running`, `metrics`, `slots`, or `activity`.
        field: &'static str,
        /// Offending timeout.
        timeout_s: f64,
        /// Interval it was compared with.
        interval_s: f64,
    },
    /// `llama.slots_interval_s` is outside 0.5..=10.0.
    #[error("llama.slots_interval_s {slots_interval_s} is outside 0.5..=10.0")]
    SlotsInterval {
        /// Offending interval.
        slots_interval_s: f64,
    },
    /// `llama.slots_max_bytes` is above 16 MiB.
    #[error("llama.slots_max_bytes {slots_max_bytes} is above 16 MiB")]
    SlotsMaxBytes {
        /// Offending cap.
        slots_max_bytes: u64,
    },
    /// A llama poll interval is outside 0.1..=60.
    #[error("llama.{field}_interval_s {interval_s} is outside 0.1..=60")]
    PollInterval {
        /// `running`, `metrics`, or `activity`.
        field: &'static str,
        /// Offending interval.
        interval_s: f64,
    },
    /// `llama.input_tail_chars` is outside 256..=32768.
    #[error("llama.input_tail_chars {input_tail_chars} is outside 256..=32768")]
    InputTail {
        /// Offending length.
        input_tail_chars: u32,
    },
    /// `llama.output_tail_chars` is outside 256..=32768.
    #[error("llama.output_tail_chars {output_tail_chars} is outside 256..=32768")]
    OutputTail {
        /// Offending length.
        output_tail_chars: u32,
    },
    /// `tty.prompt_ceiling_tps` is not finite or is outside (0, 100000].
    #[error("tty.prompt_ceiling_tps {prompt_ceiling_tps} must be finite and in (0, 100000]")]
    PromptCeiling {
        /// Offending ceiling.
        prompt_ceiling_tps: f64,
    },
    /// `tty.gen_ceiling_tps` is not finite or is outside (0, 100000].
    #[error("tty.gen_ceiling_tps {gen_ceiling_tps} must be finite and in (0, 100000]")]
    GenCeiling {
        /// Offending ceiling.
        gen_ceiling_tps: f64,
    },
    /// `tty.disk_ceiling_bps` or `tty.net_ceiling_bps` is not a usable rate.
    #[error("tty.{field} {bps} must be finite and in 1e6..=1e12")]
    RateCeiling {
        /// `disk_ceiling_bps` or `net_ceiling_bps`.
        field: &'static str,
        /// Offending bytes/s.
        bps: f64,
    },
    /// `tty.chart_bucket_s` is outside 1..=60.
    #[error("tty.chart_bucket_s {chart_bucket_s} is outside 1..=60")]
    ChartBucket {
        /// Offending bucket width.
        chart_bucket_s: u64,
    },
    /// `tty.ctx_history_h` is outside 1..=24.
    #[error("tty.ctx_history_h {ctx_history_h} is outside 1..=24")]
    CtxHistory {
        /// Offending span in hours.
        ctx_history_h: u32,
    },
    /// `[models.aliases]` has more than 32 entries.
    #[error("models.aliases has {count} entries, above the cap of 32")]
    AliasCount {
        /// Offending count.
        count: usize,
    },
    /// `[llama.backends]` has more than 32 entries.
    #[error("llama.backends has {count} entries, above the cap of 32")]
    BackendCount {
        /// Offending count.
        count: usize,
    },
    /// An alias display name is longer than 64 characters.
    #[error("models.aliases value is {chars} characters, above the cap of 64")]
    AliasValue {
        /// Offending character count.
        chars: usize,
    },
    /// `models.max_name_chars` is outside 2..=12.
    #[error("models.max_name_chars {max_name_chars} is outside 2..=12")]
    MaxNameChars {
        /// Offending length.
        max_name_chars: u32,
    },
    /// `tty.fps` is outside 1..=20.
    #[error("tty.fps {fps} is outside 1..=20")]
    Fps {
        /// Offending rate.
        fps: u32,
    },
    /// `tty.full_redraw_s` is below 1.
    #[error("tty.full_redraw_s {full_redraw_s} is < 1")]
    FullRedraw {
        /// Offending period.
        full_redraw_s: u64,
    },
    /// `tty.blank_min` is outside 0..=60.
    #[error("tty.blank_min {blank_min} is outside 0..=60")]
    BlankMin {
        /// Offending interval in minutes.
        blank_min: u32,
    },
    /// `tty.sleep_min` is outside 0..=60, or is non-zero while
    /// `tty.blank_min` is 0 or not below it. The kernel only powers down a
    /// blanked console, so sleep needs a blank first.
    #[error(
        "tty.sleep_min {sleep_min} must be 0, or <= 60 and above a non-zero blank_min (got {blank_min})"
    )]
    SleepMin {
        /// Offending interval in minutes.
        sleep_min: u32,
        /// `tty.blank_min` it was checked against.
        blank_min: u32,
    },
    /// `load.smooth_s` is non-finite or outside 0..=5.
    #[error("load.smooth_s {smooth_s} is outside 0..=5")]
    SmoothS {
        /// Offending time constant.
        smooth_s: f64,
    },
    /// `load.nominal_frac` is non-finite or outside 0.5..=1.0.
    #[error("load.nominal_frac {nominal_frac} is outside 0.5..=1.0")]
    NominalFrac {
        /// Offending fraction.
        nominal_frac: f64,
    },
    /// `load.cpu_limit_w` is non-finite or not strictly positive.
    #[error("load.cpu_limit_w {cpu_limit_w} must be finite and > 0")]
    CpuLimit {
        /// Offending wattage.
        cpu_limit_w: f64,
    },
    /// `load.gpu_idle_w` or `load.cpu_idle_w` is non-finite or negative, or
    /// `cpu_idle_w` is not below `nominal_frac × cpu_limit_w`.
    #[error("load.{field} {watts} must be finite, >= 0, and below the device limit")]
    IdleWatts {
        /// `gpu_idle_w` or `cpu_idle_w`.
        field: &'static str,
        /// Offending wattage.
        watts: f64,
    },
    /// A `[fans]` value is out of range. `reason` names the limit.
    #[error("fans: {reason}")]
    Fans {
        /// Which limit failed.
        reason: String,
    },
    /// A `[temps]` value is malformed (#74). `reason` names the key.
    #[error("temps: {reason}")]
    Temps {
        /// Which key failed, and how.
        reason: String,
    },
    /// A `[setup]` field rule is malformed (#52). `field` is its position
    /// in `[[setup.field]]`, from 0; `reason` names the problem.
    #[error("setup.field[{field}]: {reason}")]
    Setup {
        /// Index of the offending `[[setup.field]]`.
        field: usize,
        /// What is wrong with it.
        reason: String,
    },
    /// `[setup] specs_dir` is not an absolute path of a sane length (#92).
    /// The directory is not opened here.
    #[error("setup.specs_dir: {reason}")]
    SpecsDir {
        /// What is wrong with the path.
        reason: String,
    },
    /// `tty.size` is below the layout floor or above the console bound.
    #[error(
        "tty.size {cols}x{rows} is outside {min_cols}x{min_rows}..={max_cols}x{max_rows}",
        min_cols = crate::tty::layout::MIN_COLS,
        min_rows = crate::tty::layout::MIN_ROWS,
        max_cols = TTY_SIZE_MAX_COLS,
        max_rows = TTY_SIZE_MAX_ROWS
    )]
    TtySize {
        /// Requested columns.
        cols: u16,
        /// Requested rows.
        rows: u16,
    },
    /// `grid.size` is below the layout floor or above the console bound.
    /// Same limits as [`Self::TtySize`].
    #[error(
        "grid.size {cols}x{rows} is outside {min_cols}x{min_rows}..={max_cols}x{max_rows}",
        min_cols = crate::tty::layout::MIN_COLS,
        min_rows = crate::tty::layout::MIN_ROWS,
        max_cols = TTY_SIZE_MAX_COLS,
        max_rows = TTY_SIZE_MAX_ROWS
    )]
    GridSize {
        /// Requested columns.
        cols: u16,
        /// Requested rows.
        rows: u16,
    },
    /// `grid.path` is not an absolute path to a file.
    #[error("grid.path {path:?}: {reason}")]
    GridPath {
        /// The configured path.
        path: PathBuf,
        /// What is wrong with it.
        reason: &'static str,
    },
    /// `[jobs] dir` is not an absolute path of a sane length.
    /// The directory is not opened here.
    #[error("jobs.dir: {reason}")]
    JobsDir {
        /// What is wrong with the path.
        reason: String,
    },
    /// Invalid GPU selection or per-device override.
    #[error("gpu: {reason}")]
    Gpu { reason: String },
    /// `[jobs] stale_s` is outside 10..=3600.
    #[error("jobs.stale_s {stale_s} is outside 10..=3600")]
    JobsStale {
        /// Offending age in seconds.
        stale_s: u64,
    },
}

/// `[collector]`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Collector {
    /// Sample period in seconds.
    #[serde(default = "defaults::tick_s")]
    pub tick_s: f64,
    /// CPU percent window in seconds. Inclusive lower bound is `tick_s`.
    #[serde(default = "defaults::cpu_window_s")]
    pub cpu_window_s: f64,
    /// How many busiest CPUs feed `cpu_topk_pct`.
    #[serde(default = "defaults::cpu_top_k")]
    pub cpu_top_k: u32,
}

/// `[llama]`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Llama {
    /// `false` turns llama-swap polling off. The watcher then never dials
    /// `url`, publishes `ai = idle` with no models, and the tty shows NO LLAMA.
    #[serde(default = "defaults::enabled")]
    pub enabled: bool,
    /// llama-swap base URL. Loopback IP literal only. Point it at llama-swap
    /// itself: a proxy in front of it may hide `/slots` and `/api/metrics`.
    #[serde(default = "defaults::url")]
    pub url: String,
    /// Seconds between `/running` polls.
    #[serde(default = "defaults::running_interval_s")]
    pub running_interval_s: f64,
    /// Deadline for one `/running` poll.
    #[serde(default = "defaults::running_timeout_s")]
    pub running_timeout_s: f64,
    /// Seconds between `/metrics` polls.
    #[serde(default = "defaults::metrics_interval_s")]
    pub metrics_interval_s: f64,
    /// Deadline for one `/metrics` poll.
    #[serde(default = "defaults::metrics_timeout_s")]
    pub metrics_timeout_s: f64,
    /// Seconds between `/slots` polls.
    #[serde(default = "defaults::slots_interval_s")]
    pub slots_interval_s: f64,
    /// Deadline for one `/slots` poll.
    #[serde(default = "defaults::slots_timeout_s")]
    pub slots_timeout_s: f64,
    /// Maximum accepted `/slots` body.
    #[serde(default = "defaults::slots_max_bytes")]
    pub slots_max_bytes: u64,
    /// Seconds between activity polls.
    #[serde(default = "defaults::activity_interval_s")]
    pub activity_interval_s: f64,
    /// Deadline for one activity poll.
    #[serde(default = "defaults::activity_timeout_s")]
    pub activity_timeout_s: f64,
    /// Characters kept from the input side of slot text.
    #[serde(default = "defaults::input_tail_chars")]
    pub input_tail_chars: u32,
    /// Characters kept from the output side of slot text.
    #[serde(default = "defaults::output_tail_chars")]
    pub output_tail_chars: u32,
    /// `[llama.backends]`: model id to `llamacpp`, `sglang`, `vllm`,
    /// `strata`, `tqllm` or `openai`, over what the launch command says
    /// (T72).
    /// Unknown words fail the parse; ids that are not loaded are fine.
    #[serde(default = "defaults::backends")]
    pub backends: BTreeMap<String, Backend>,
}

/// `[models]`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Models {
    /// Truncate sanitised model names to this many characters, before the ellipsis.
    #[serde(default = "defaults::max_name_chars")]
    pub max_name_chars: u32,
    /// llama-swap model id to display name.
    #[serde(default = "defaults::aliases")]
    pub aliases: BTreeMap<String, String>,
}

/// How `[load]` picks each device's idle floor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IdleMode {
    /// The lowest 10 s mean draw seen since the watcher started, ignoring the
    /// first 30 s after start or after the source reappears. The configured
    /// watts hold until the first mean; after that the floor may sit above
    /// them. It never rises, so sustained load cannot become the new idle,
    /// and it stays at or below `(nominal_frac - 0.1) × limit`. A box loaded
    /// from boot should use `Fixed`.
    Auto,
    /// Use `gpu_idle_w` and `cpu_idle_w` as they are.
    Fixed,
}

/// `[load]`. Bottleneck activity: each device's draw over its own headroom.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Load {
    /// Socket power that counts as the CPU fully busy, in watts.
    #[serde(default = "defaults::cpu_limit_w")]
    pub cpu_limit_w: f64,
    /// `"auto"` (lowest seen, capped at the watts below) or `"fixed"`.
    #[serde(default = "defaults::idle")]
    pub idle: IdleMode,
    /// GPU idle floor in watts. With `auto` the floor starts here until learned.
    #[serde(default = "defaults::gpu_idle_w")]
    pub gpu_idle_w: f64,
    /// CPU socket idle floor in watts. With `auto` the floor starts here until learned.
    #[serde(default = "defaults::cpu_idle_w")]
    pub cpu_idle_w: f64,
    /// EMA time constant in seconds. `0` disables smoothing.
    #[serde(default = "defaults::smooth_s")]
    pub smooth_s: f64,
    /// Share of each device's limit that reads 100 %. A device's fraction is
    /// `(w - idle) / (nominal_frac × limit - idle)`, so sustained heavy load
    /// reads about 100 and a spike up to the 125 % peg.
    #[serde(default = "defaults::nominal_frac")]
    pub nominal_frac: f64,
}

/// `[tty]`.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tty {
    /// Console redraws per second.
    #[serde(default = "defaults::fps")]
    pub fps: u32,
    /// Seconds between full console redraws.
    #[serde(default = "defaults::full_redraw_s")]
    pub full_redraw_s: u64,
    /// Generation (decode) tok/s at the top of the tty's log-scaled rate
    /// scales. Separate from the writer's `[dial] ceiling_tps`.
    #[serde(default = "defaults::gen_ceiling_tps")]
    pub gen_ceiling_tps: f64,
    /// Prompt (prefill) tok/s at the top of the tty's log-scaled rate scales.
    #[serde(default = "defaults::prompt_ceiling_tps")]
    pub prompt_ceiling_tps: f64,
    /// Seconds of token-rate history in one tty chart column.
    #[serde(default = "defaults::chart_bucket_s")]
    pub chart_bucket_s: u64,
    /// Chart resolution. See [`ChartGlyphs`].
    #[serde(default)]
    pub chart_glyphs: ChartGlyphs,
    /// `true` draws each gauge bar cell as a segment, a half block one pixel
    /// short of the cell, so a bar shows a hairline between cells (#165):
    /// U+E584 in the grid file, and on tty11 with a llama-hack font. The
    /// default `false` draws solid `▄` bars everywhere (#170).
    #[serde(default)]
    pub bar_segments: bool,
    /// `false` hides the IN/OUT llama text panels and gives their rows to the
    /// chart and RECENT. The poller then keeps no prompt or generated text
    /// (RR-LV1). `llama-watch run --no-text` forces this off.
    #[serde(default = "defaults::show_text")]
    pub show_text: bool,
    /// How the IN panel shows the prompt tail. See [`PromptView`].
    #[serde(default)]
    pub prompt_view: PromptView,
    /// Hours of per-slot context history in the SLOTS sparklines, 1..=24.
    #[serde(default = "defaults::ctx_history_h")]
    pub ctx_history_h: u32,
    /// Minutes without a keypress before the kernel blanks the console,
    /// 0..=60; 0 (default) sends nothing. Sent once at start-up as
    /// `ESC [ 9 ; n ]`. On KMS the blank is also DPMS standby.
    #[serde(default)]
    pub blank_min: u32,
    /// Minutes without a keypress before the monitor powers down, 0..=60;
    /// 0 (default) sends nothing. Non-zero must be above a non-zero
    /// `blank_min`. The kernel counts powerdown from the blank, so the
    /// watcher sends `ESC [ 14 ; sleep_min - blank_min ]` once at start-up.
    #[serde(default)]
    pub sleep_min: u32,
    /// Console font the root pre-step `llama-watch tty-setup` loads on
    /// tty11. See [`TtyFont`].
    #[serde(default)]
    pub font: TtyFont,
    /// Console size the root pre-step sets on tty11 after the font, or
    /// `None` (default) to keep the size the kernel picked. `"COLSxROWS"`.
    #[serde(default)]
    pub size: Option<TtySize>,
    /// The 16 colours tty11 shows (#26). `"llama"` (default) loads
    /// llama-bored's heat palette (`llama_core::palette::LLAMA`) with
    /// `ESC ] P` at start and on every full redraw; `"vga"` leaves the
    /// kernel's colours (one `ESC ] R` at start).
    #[serde(default)]
    pub palette: Palette,
    /// Three-decade disk bar ceiling, bytes/s. 7e9 makes 12 MB/s of writes
    /// a visible bar on a 7 GB/s disk.
    #[serde(default = "defaults::disk_ceiling_bps")]
    pub disk_ceiling_bps: f64,
    /// NET bar ceiling, bytes/s. Unset sums the speeds of the physical
    /// links that are up (1 Gbit for one without a positive speed), or
    /// 1 Gbit when none is up.
    #[serde(default)]
    pub net_ceiling_bps: Option<f64>,
}

/// `tty.font`: which bundled Hack console font tty11 loads. All three have
/// the same glyphs. At 1920x1080: 12x24 gives 160x45, 12x22 160x49 (two more
/// rows on a short screen), 10x18 192x60 (#73: a 1080p screen viewed up
/// close, room for FANS and TEMPS).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
pub enum TtyFont {
    /// `llama-hack-12x24.psfu` (default).
    #[default]
    #[serde(rename = "12x24")]
    Hack12x24,
    /// `llama-hack-12x22.psfu`.
    #[serde(rename = "12x22")]
    Hack12x22,
    /// `llama-hack-10x18.psfu` (#73).
    #[serde(rename = "10x18")]
    Hack10x18,
}

impl TtyFont {
    /// File name under the install's font directory. A fixed string per
    /// variant: no config text reaches a path.
    #[must_use]
    pub fn file_name(self) -> &'static str {
        match self {
            Self::Hack12x24 => "llama-hack-12x24.psfu",
            Self::Hack12x22 => "llama-hack-12x22.psfu",
            Self::Hack10x18 => "llama-hack-10x18.psfu",
        }
    }
}

/// Largest `tty.size` columns. The console itself allows more; the layout
/// has nothing to gain past this.
pub const TTY_SIZE_MAX_COLS: u16 = 1024;
/// Largest `tty.size` rows.
pub const TTY_SIZE_MAX_ROWS: u16 = 512;

/// `tty.size`: columns and rows. Parsed from `"COLSxROWS"`: ASCII digits
/// without a leading zero or sign, a lowercase `x`, nothing else. Bounds are
/// checked by [`Config::validate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TtySize {
    /// Columns.
    pub cols: u16,
    /// Rows.
    pub rows: u16,
}

impl TtySize {
    /// `"160x49"`. `None` for anything else.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        let (cols, rows) = text.split_once('x')?;
        Some(Self {
            cols: dimension(cols)?,
            rows: dimension(rows)?,
        })
    }

    /// Inside the layout floor and the console bound. `[tty] size` and
    /// `[grid] size` both use this.
    #[must_use]
    fn allowed(self) -> bool {
        (crate::tty::layout::MIN_COLS..=TTY_SIZE_MAX_COLS).contains(&self.cols)
            && (crate::tty::layout::MIN_ROWS..=TTY_SIZE_MAX_ROWS).contains(&self.rows)
    }
}

/// `[grid] size`. Missing means unset. A present value uses [`TtySize::parse`].
fn deserialize_grid_size<'de, D>(deserializer: D) -> Result<Option<TtySize>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let text = String::deserialize(deserializer)?;
    TtySize::parse(&text).map(Some).ok_or_else(|| {
        serde::de::Error::custom("grid.size must be \"COLSxROWS\", such as \"160x49\"")
    })
}

fn dimension(text: &str) -> Option<u16> {
    let digits = text.as_bytes();
    if digits.is_empty() || digits[0] == b'0' || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    text.parse().ok()
}

impl<'de> Deserialize<'de> for TtySize {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        Self::parse(&text).ok_or_else(|| {
            serde::de::Error::custom("tty.size must be \"COLSxROWS\", such as \"160x49\"")
        })
    }
}

/// `tty.prompt_view`: whether chat-template control tokens stay in IN.
///
/// Either way the S12 sanitiser runs last on the text.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PromptView {
    /// Strip `<|im_start|>`, `[INST]`, `<think>` and the like, and mark each
    /// role turn with a `-- user --` label line.
    #[default]
    Clean,
    /// The prompt tail as llama-server holds it.
    Raw,
}

/// `tty.chart_glyphs`: which block glyphs the token chart draws with.
///
/// Whether `setfont` loaded a llama-hack font (`tty.font`) cannot be seen from the
/// watcher, so this is a setting. `halves` is the code default and uses only
/// glyphs eurlatgr has; `packaging/watch.example.toml` sets `eighths`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChartGlyphs {
    /// `▄ ▀ █`: 2 levels per row. Renders with eurlatgr.
    #[default]
    Halves,
    /// Lower eighths `▁`–`▇` and `█`: 8 levels per row. The falling half
    /// inverts the lower eighths. Needs a llama-hack font (12x24, 12x22 or 10x18).
    Eighths,
}

/// `[fans]`: read-only fan speeds, for the tty and llama-metrics.
///
/// Off by default. The watcher only reads `fanN_input`, `fanN_label`,
/// `pwmN` and `pwmN_enable`; it never writes them. The snapshot carries rpm
/// and pwm as numbers for llama-metrics (#11).
///
/// Enabled without `hwmon`, every `fanN_input` on every hwmon chip is
/// discovered (#74), filtered by `allow` and `block` like `[temps]`. The
/// older `hwmon` + `channels` (+ `labels`) are shorthand for `allow =
/// ["<hwmon>:fanN", ...]` with those labels, in that order; they cannot be
/// combined with `allow`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fans {
    /// `true` draws the FANS panel on tty11.
    #[serde(default)]
    pub enabled: bool,
    /// Shorthand: the one hwmon `name` to read, e.g. `nct6798`. Never the
    /// `hwmonN` number, which changes across reboots.
    #[serde(default)]
    pub hwmon: String,
    /// Shorthand: fan indices `N` for `fanN_input`, 1..=16, at most 8.
    #[serde(default)]
    pub channels: Vec<u32>,
    /// Shorthand: one label per channel, at most 10 characters. Default
    /// `fanN`.
    #[serde(default)]
    pub labels: Option<Vec<String>>,
    /// Empty: every fan discovered. Otherwise only the matches (`chip`,
    /// `chip:fanN`, `chip:<fanN_label>`), shown even if they never spun.
    #[serde(default)]
    pub allow: Vec<String>,
    /// Hidden, always: beats `allow` and the shorthand.
    #[serde(default)]
    pub block: Vec<String>,
    /// Row labels, at most 10 characters: `"chip:fanN" = "rad top"`. Exact
    /// keys; wins over `labels`.
    #[serde(default)]
    pub rename: BTreeMap<String, String>,
    /// Keep the built-in junk rule: a discovered fan that has never read
    /// above 0 rpm this run (an empty header) is hidden.
    #[serde(default = "defaults::enabled")]
    pub defaults: bool,
}

impl Default for Fans {
    fn default() -> Self {
        Self {
            enabled: false,
            hwmon: String::new(),
            channels: Vec::new(),
            labels: None,
            allow: Vec::new(),
            block: Vec::new(),
            rename: BTreeMap::new(),
            defaults: true,
        }
    }
}

/// Most fans the panel shows.
pub const MAX_FANS: usize = 8;
/// Longest fan label, in characters.
pub const MAX_FAN_LABEL: usize = 10;
const MAX_FAN_HWMON: usize = 32;

impl Fans {
    /// Labels for [`Self::channels`], in order: the configured label reduced
    /// to printable ASCII, or `fanN` when there is none or it is blank.
    #[must_use]
    pub fn resolved_labels(&self) -> Vec<String> {
        self.channels
            .iter()
            .enumerate()
            .map(|(i, channel)| {
                let given = self
                    .labels
                    .as_ref()
                    .and_then(|labels| labels.get(i))
                    .map(|label| printable_ascii(label, MAX_FAN_LABEL))
                    .unwrap_or_default();
                if given.trim().is_empty() {
                    format!("fan{channel}")
                } else {
                    given.trim().to_owned()
                }
            })
            .collect()
    }

    /// `true` when the older `hwmon` / `channels` / `labels` keys are set.
    #[must_use]
    pub fn uses_shorthand(&self) -> bool {
        !self.hwmon.is_empty() || !self.channels.is_empty() || self.labels.is_some()
    }

    fn validate(&self) -> Result<(), String> {
        if self.uses_shorthand() && !self.allow.is_empty() {
            return Err(
                "hwmon/channels/labels and allow cannot both be set; hwmon + channels is shorthand for allow = [\"<hwmon>:fanN\", ...]"
                    .to_owned(),
            );
        }
        check_patterns(&self.allow, &self.block)?;
        check_rename(&self.rename, MAX_FAN_LABEL)?;
        self.validate_shorthand().map_err(str::to_owned)
    }

    fn validate_shorthand(&self) -> Result<(), &'static str> {
        if self.channels.len() > MAX_FANS {
            return Err("at most 8 channels");
        }
        if self.channels.iter().any(|n| !(1..=16).contains(n)) {
            return Err("channels must be 1..=16");
        }
        let mut seen = self.channels.clone();
        seen.sort_unstable();
        seen.dedup();
        if seen.len() != self.channels.len() {
            return Err("channels must not repeat");
        }
        if let Some(labels) = &self.labels {
            if labels.len() != self.channels.len() {
                return Err("labels must match channels in length");
            }
            if labels.iter().any(|l| l.chars().count() > MAX_FAN_LABEL) {
                return Err("labels must be at most 10 characters");
            }
        }
        if self.hwmon.chars().count() > MAX_FAN_HWMON
            || self
                .hwmon
                .chars()
                .any(|ch| !ch.is_ascii_graphic() || ch == '/')
        {
            return Err("hwmon must be a plain name of printable ASCII, at most 32");
        }
        if !self.enabled {
            return Ok(());
        }
        if self.hwmon.is_empty() && (!self.channels.is_empty() || self.labels.is_some()) {
            return Err("channels and labels need hwmon");
        }
        if !self.hwmon.is_empty() && self.channels.is_empty() {
            return Err("hwmon needs channels; for every fan on a chip use allow = [\"<chip>\"]");
        }
        Ok(())
    }
}

/// `[temps]`: the TEMPS panel and `llamabored_temperature_celsius` (#74).
///
/// On by default. Every `/sys/class/hwmon/*/tempN_input` is discovered
/// (read only), bogus inputs are dropped, and the rest is shown grouped by
/// device. Patterns are globs (`*` any run, `?` one character) over the
/// chip (`nct6798`, `nvme-345a`) or `chip:sensor` (`nct6798:AUXTIN*`); a
/// sensor without a `tempN_label` is `tempN`. See
/// [`crate::sources::temps`] for the filter order.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Temps {
    /// `false` reads no temperatures, draws no TEMPS panel and exports no
    /// `llamabored_temperature_celsius`.
    #[serde(default = "defaults::enabled")]
    pub enabled: bool,
    /// Keep the built-in junk rules: the Super-I/O exclusions
    /// ([`crate::sources::temps::DEFAULT_BLOCK`]) and the unchanging-input
    /// rule. The plausible range always applies.
    #[serde(default = "defaults::enabled")]
    pub defaults: bool,
    /// Empty: every sensor discovered. Otherwise only the matches, which
    /// then pass the built-in junk rules too (never the plausible range).
    #[serde(default)]
    pub allow: Vec<String>,
    /// Hidden, always: beats `allow`.
    #[serde(default)]
    pub block: Vec<String>,
    /// Display names on tty11: `"chip:sensor"` renames one item, `"chip"`
    /// renames its row. Exact keys, not globs. The export keeps the raw
    /// names.
    #[serde(default)]
    pub rename: BTreeMap<String, String>,
    /// Warning colour from this many °C, by pattern; the most specific
    /// (`chip:sensor`) match wins. Default: the chip's `tempN_max`, else
    /// the kind's ([`crate::sources::temps::kind_limits`]: 80 for a CPU,
    /// 45 for a coolant).
    #[serde(default)]
    pub warn: BTreeMap<String, f64>,
    /// Critical colour from this many °C, by pattern. Default: the chip's
    /// `tempN_crit`, else the kind's ([`crate::sources::temps::kind_limits`]:
    /// 90 for a CPU, 50 for a coolant).
    #[serde(default)]
    pub crit: BTreeMap<String, f64>,
}

impl Default for Temps {
    fn default() -> Self {
        Self {
            enabled: true,
            defaults: true,
            allow: Vec::new(),
            block: Vec::new(),
            rename: BTreeMap::new(),
            warn: BTreeMap::new(),
            crit: BTreeMap::new(),
        }
    }
}

/// Most entries in each `[temps]` list or map.
pub const MAX_TEMP_PATTERNS: usize = 32;
/// Longest `[temps]` pattern or rename key, in characters.
pub const MAX_TEMP_PATTERN: usize = 64;
/// Longest `[temps] rename` value, in characters.
pub const MAX_TEMP_RENAME: usize = 12;

/// `allow` and `block`: at most [`MAX_TEMP_PATTERNS`] valid globs each.
fn check_patterns(allow: &[String], block: &[String]) -> Result<(), String> {
    for (key, list) in [("allow", allow), ("block", block)] {
        if list.len() > MAX_TEMP_PATTERNS {
            return Err(format!("{key} has more than {MAX_TEMP_PATTERNS} patterns"));
        }
        if let Some(bad) = list.iter().find(|p| !pattern_ok(p)) {
            return Err(format!(
                "{key} pattern {bad:?} is not a valid glob: {PATTERN_RULE}"
            ));
        }
    }
    Ok(())
}

/// What a `[temps]` / `[fans]` pattern must be.
const PATTERN_RULE: &str = "\"chip\" or \"chip:sensor\", printable ASCII, at most 64 characters, \
     with * and ? as the only wildcards";

fn pattern_ok(text: &str) -> bool {
    text.chars().count() <= MAX_TEMP_PATTERN
        && crate::sources::chips::Pattern::parse(text).is_some()
}

/// `rename`: exact `chip` or `chip:sensor` keys (no wildcards), values of
/// 1..=`cap` printable ASCII characters.
fn check_rename(rename: &BTreeMap<String, String>, cap: usize) -> Result<(), String> {
    if rename.len() > MAX_TEMP_PATTERNS {
        return Err(format!("rename has more than {MAX_TEMP_PATTERNS} entries"));
    }
    for (key, value) in rename {
        if !pattern_ok(key) || key.contains(['*', '?']) {
            return Err(format!(
                "rename key {key:?} must be an exact \"chip\" or \"chip:sensor\""
            ));
        }
        if value.trim().is_empty()
            || value.chars().count() > cap
            || !value.chars().all(|ch| ch == ' ' || ch.is_ascii_graphic())
        {
            return Err(format!(
                "rename {key:?} must be 1..={cap} printable ASCII characters"
            ));
        }
    }
    Ok(())
}

impl Temps {
    fn validate(&self) -> Result<(), String> {
        check_patterns(&self.allow, &self.block)?;
        check_rename(&self.rename, MAX_TEMP_RENAME)?;
        for (name, map) in [("warn", &self.warn), ("crit", &self.crit)] {
            if map.len() > MAX_TEMP_PATTERNS {
                return Err(format!("{name} has more than {MAX_TEMP_PATTERNS} entries"));
            }
            for (key, c) in map {
                if !pattern_ok(key) {
                    return Err(format!(
                        "{name} key {key:?} is not a valid glob: {PATTERN_RULE}"
                    ));
                }
                if !c.is_finite() || !(1.0..=150.0).contains(c) {
                    return Err(format!("{name} {key:?} must be 1..=150 C"));
                }
            }
        }
        for (key, warn) in &self.warn {
            if let Some(crit) = self.crit.get(key)
                && warn >= crit
            {
                return Err(format!("warn {key:?} must be below crit"));
            }
        }
        Ok(())
    }
}

/// Printable ASCII only: other characters become `?`. At most `cap` chars.
fn printable_ascii(text: &str, cap: usize) -> String {
    text.chars()
        .take(cap)
        .map(|ch| {
            if ch == ' ' || ch.is_ascii_graphic() {
                ch
            } else {
                '?'
            }
        })
        .collect()
}

/// Device selection: all GPUs, or explicit index, UUID, PCI address or name selectors.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum GpuDevices {
    /// `"all"` selects all discovered devices.
    All(String),
    /// Explicit device selectors.
    Selectors(Vec<String>),
}

impl Default for GpuDevices {
    fn default() -> Self {
        Self::All("all".into())
    }
}

/// Optional per-device GPU selection and presentation.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuConfig {
    /// `"all"` (default), or a list of device selectors.
    #[serde(default)]
    pub devices: GpuDevices,
    /// Short labels, keyed by selector.
    #[serde(default)]
    pub labels: std::collections::BTreeMap<String, String>,
    /// Idle draw in watts, keyed by selector.
    #[serde(default)]
    pub idle_w: std::collections::BTreeMap<String, f64>,
    /// Blower or card fan, keyed by selector. The value is
    /// `"<hwmon name>/fanN"` ([`parse_gpu_fan`]). The chip is resolved by
    /// its hwmon `name`, and only `fanN_input` is read.
    #[serde(default)]
    pub fan: std::collections::BTreeMap<String, String>,
}

/// `"<hwmon name>/fanN"`. `None` when the chip name or the fan number is
/// not a plain token. `fan0` is rejected; hwmon fans are numbered from 1.
pub(crate) fn parse_gpu_fan(value: &str) -> Option<(String, u32)> {
    let (chip, fan) = value.split_once('/')?;
    let chip_ok = !chip.is_empty()
        && chip.len() <= 32
        && chip
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));
    if !chip_ok || chip == "." || chip == ".." {
        return None;
    }
    let number = fan.strip_prefix("fan")?;
    if number.is_empty() || !number.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let channel: u32 = number.parse().ok()?;
    if channel == 0 || channel > 32 {
        return None;
    }
    Some((chip.to_owned(), channel))
}

/// Short display name from an NVML device name.
///
/// Vendor and family words are dropped. A model token keeps the part before
/// a hyphen, so `NVIDIA GeForce RTX 3090` is `3090` and
/// `Tesla V100-PCIE-32GB` is `V100`. With nothing usable, the label is
/// `GPU` plus the NVML index.
pub fn short_gpu_label(name: &str, index: u32) -> String {
    const FILLER: &[&str] = &["nvidia", "geforce", "tesla", "quadro", "rtx", "gtx"];
    let mut parts = Vec::new();
    for word in name.split_whitespace() {
        let bare = word.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-');
        if bare.is_empty()
            || FILLER
                .iter()
                .any(|filler| bare.eq_ignore_ascii_case(filler))
        {
            continue;
        }
        parts.push(bare);
    }
    if let Some(token) = parts
        .iter()
        .find(|token| token.chars().any(|c| c.is_ascii_digit()))
    {
        let model = token.split('-').next().unwrap_or(token);
        if !model.is_empty() {
            return model.to_owned();
        }
    }
    parts
        .first()
        .map(|token| (*token).to_owned())
        .unwrap_or_else(|| format!("GPU{index}"))
}

impl GpuConfig {
    /// Match an index, UUID, PCI bus address, or case-insensitive full name.
    pub fn matches(selector: &str, device: &crate::sources::gpu::GpuDeviceIdentity) -> bool {
        Self::rank(selector, device).is_some()
    }

    /// Specificity of a matching selector: uuid, then PCI, then name, then index.
    /// Equal ranks keep the lexicographically first key.
    fn rank(selector: &str, device: &crate::sources::gpu::GpuDeviceIdentity) -> Option<u8> {
        fn pci(s: &str) -> Option<(u32, u8, u8, u8)> {
            let mut parts = s.split([':', '.']);
            let (domain, bus, slot, function) =
                (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
            if parts.next().is_some() {
                return None;
            }
            Some((
                u32::from_str_radix(domain, 16).ok()?,
                u8::from_str_radix(bus, 16).ok()?,
                u8::from_str_radix(slot, 16).ok()?,
                u8::from_str_radix(function, 16).ok()?,
            ))
        }
        if device
            .uuid
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case(selector))
        {
            return Some(0);
        }
        if device
            .pci_bus_id
            .as_deref()
            .and_then(pci)
            .is_some_and(|bus| pci(selector) == Some(bus))
        {
            return Some(1);
        }
        if device
            .name
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case(selector))
        {
            return Some(2);
        }
        if selector.parse::<u32>().ok() == Some(device.index) {
            return Some(3);
        }
        None
    }

    fn best<'a, T>(
        map: &'a std::collections::BTreeMap<String, T>,
        device: &crate::sources::gpu::GpuDeviceIdentity,
    ) -> Option<&'a T> {
        map.iter()
            .filter_map(|(selector, value)| {
                Self::rank(selector, device).map(|rank| (rank, selector.as_str(), value))
            })
            .min_by_key(|(rank, selector, _)| (*rank, *selector))
            .map(|(_, _, value)| value)
    }

    pub fn selects(&self, device: &crate::sources::gpu::GpuDeviceIdentity) -> bool {
        match &self.devices {
            GpuDevices::All(_) => true,
            GpuDevices::Selectors(selectors) => selectors.iter().any(|s| Self::matches(s, device)),
        }
    }

    /// Configured or generic short display label.
    pub fn label(&self, device: &crate::sources::gpu::GpuDeviceIdentity) -> String {
        Self::best(&self.labels, device).map_or_else(
            || {
                device.name.as_deref().map_or_else(
                    || format!("GPU{}", device.index),
                    |name| short_gpu_label(name, device.index),
                )
            },
            |label| label.clone(),
        )
    }

    /// Configured idle draw, otherwise the legacy default.
    pub fn idle_w(&self, device: &crate::sources::gpu::GpuDeviceIdentity, default: f64) -> f64 {
        Self::best(&self.idle_w, device).copied().unwrap_or(default)
    }

    /// Configured `"<hwmon name>/fanN"` for this device, if any.
    pub fn fan_spec(&self, device: &crate::sources::gpu::GpuDeviceIdentity) -> Option<&str> {
        Self::best(&self.fan, device).map(String::as_str)
    }

    fn validate(&self) -> Result<(), InvalidWatchConfig> {
        let bad = |reason: &str| InvalidWatchConfig::Gpu {
            reason: reason.into(),
        };
        let valid_selector = |s: &str| {
            !s.is_empty() && s.trim() == s && s.len() <= 128 && !s.chars().any(char::is_control)
        };
        match &self.devices {
            GpuDevices::All(s)
                if s.eq_ignore_ascii_case("all") || s.eq_ignore_ascii_case("default") => {}
            GpuDevices::All(_) => {
                return Err(bad("devices must be all, default, or a selector list"));
            }
            GpuDevices::Selectors(v) if !v.is_empty() && v.iter().all(|s| valid_selector(s)) => {
                let mut seen = std::collections::BTreeSet::new();
                if v.iter().any(|s| !seen.insert(s.to_ascii_lowercase())) {
                    return Err(bad("duplicate device selector"));
                }
            }
            GpuDevices::Selectors(_) => {
                return Err(bad("devices must contain non-empty selectors"));
            }
        }
        for (selector, label) in &self.labels {
            if !valid_selector(selector)
                || label.is_empty()
                || label.trim() != label
                || label.len() > 24
                || label.chars().any(char::is_control)
            {
                return Err(bad("invalid label selector or label"));
            }
        }
        for (selector, watts) in &self.idle_w {
            if !valid_selector(selector) || !watts.is_finite() || *watts < 0.0 {
                return Err(bad("invalid idle_w selector or wattage"));
            }
        }
        for (selector, spec) in &self.fan {
            if !valid_selector(selector) || parse_gpu_fan(spec).is_none() {
                return Err(bad("invalid fan selector or hwmon fan"));
            }
        }
        Ok(())
    }
}

/// Parsed watcher configuration, not yet checked by [`Config::validate`].
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Collector timing and CPU top-k.
    #[serde(default)]
    pub collector: Collector,
    /// Llama poll targets and caps.
    #[serde(default)]
    pub llama: Llama,
    /// Model name length and aliases.
    #[serde(default)]
    pub models: Models,
    /// tty11 redraw.
    #[serde(default)]
    pub tty: Tty,
    /// Power-weighted activity.
    #[serde(default)]
    pub load: Load,
    /// GPU selection and per-device overrides.
    #[serde(default)]
    pub gpu: GpuConfig,
    /// Read-only fan panel on tty11. Off by default.
    #[serde(default)]
    pub fans: Fans,
    /// Every hwmon temperature, the TEMPS panel (#74). On by default.
    #[serde(default)]
    pub temps: Temps,
    /// Which launch settings tty11's SETUP block shows (#52).
    #[serde(default)]
    pub setup: Setup,
    /// The full-Unicode grid file for llama-view (#107). Off by default.
    #[serde(default)]
    pub grid: GridFile,
    /// Batch-job status files for the job view. Unset `dir` reads nothing.
    #[serde(default)]
    pub jobs: Jobs,
}

/// Where `[grid] path` points unless the config says otherwise: a directory
/// tmpfiles creates for it (`/etc/tmpfiles.d/llama-bored.conf`), apart from
/// the snapshot's so the group that reads this one cannot read that one.
pub const DEFAULT_GRID_PATH: &str = "/run/llama-watch-grid/grid";

/// Longest `[grid] path`, in bytes.
pub const MAX_GRID_PATH_BYTES: usize = 4096;

/// `[grid]`: publish each laid-out frame as a file (`llama_core::gridfile`)
/// so llama-view can show the dashboard with the original characters and
/// exact RGB (#107). Unset [`GridFile::size`] publishes the console frame's
/// cells. A different size is a second layout of the same frame (#115).
/// [`GridFile::exact_colors`] writes a ramp on the cells that have one
/// (#116); it defaults on, and `false` restores the palette RGB. The
/// console stays as it is either way.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GridFile {
    /// Write the file. Off by default: with it off nothing is written and
    /// nothing is built for the file.
    #[serde(default)]
    pub enabled: bool,
    /// The file. Absolute; its directory has to exist and be writable by the
    /// watcher (tmpfiles does that for the default).
    #[serde(default = "defaults::grid_path")]
    pub path: PathBuf,
    /// `"COLSxROWS"`, parsed like [`Tty::size`] and bounded the same way.
    /// Unset, or equal to the console's actual size, publishes that frame
    /// when exact colours are off. Otherwise the file is laid out again,
    /// at this size or at the console size when only the ramp differs.
    #[serde(default, deserialize_with = "deserialize_grid_size")]
    pub size: Option<TtySize>,
    /// Ramp colours in the file (#116). On when the file is enabled.
    /// `false` writes each cell's palette colour. The console is the
    /// palette either way.
    #[serde(default = "defaults::enabled")]
    pub exact_colors: bool,
}

impl Default for GridFile {
    fn default() -> Self {
        Self {
            enabled: false,
            path: defaults::grid_path(),
            size: None,
            exact_colors: true,
        }
    }
}

impl GridFile {
    fn validate(&self) -> Result<(), &'static str> {
        let text = self.path.as_os_str().as_encoded_bytes();
        if text.len() > MAX_GRID_PATH_BYTES {
            return Err("is too long");
        }
        if text.contains(&0) {
            return Err("contains a NUL byte");
        }
        if !self.path.is_absolute() {
            return Err("is not absolute");
        }
        if self.path.file_name().is_none() {
            return Err("has no file name");
        }
        Ok(())
    }
}

/// `[setup]`: the rules that pick tty11's SETUP rows from a model's
/// launch command, its engine's own reports, and an optional per-model
/// spec file (#52, #92).
///
/// The built-in rules (`src/setup_defaults.toml`) cover the upstream
/// llama.cpp, vLLM and SGLang flags. `[[setup.field]]` entries extend them;
/// `defaults = false` drops the built-in set so only the listed fields
/// apply. [`crate::setup_rules`] checks every rule at load and enforces the
/// display limits whatever a rule says. `specs_dir` is checked here and
/// not opened; an unset directory reads no spec files.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Setup {
    /// Keep the built-in rules. `false` uses only `field`.
    #[serde(default = "defaults::enabled")]
    pub defaults: bool,
    /// Field rules, in addition to (or instead of) the built-in ones.
    #[serde(default)]
    pub field: Vec<SetupField>,
    /// Directory of `<model-id>.json` entry specs (#92). Unset reads nothing.
    /// Absolute, and not opened at load.
    #[serde(default)]
    pub specs_dir: Option<PathBuf>,
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            defaults: true,
            field: Vec::new(),
            specs_dir: None,
        }
    }
}

/// `[jobs]`: a directory of `<name>.json` status files for the job view.
/// Unset `dir` (the default) opens nothing and the dashboard is unchanged.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Jobs {
    /// Absolute directory of job status files. Unset reads nothing.
    /// Not opened at load.
    #[serde(default)]
    pub dir: Option<PathBuf>,
    /// A file whose mtime is older than this many seconds is not shown.
    #[serde(default = "defaults::jobs_stale_s")]
    pub stale_s: u64,
}

impl Default for Jobs {
    fn default() -> Self {
        Self {
            dir: None,
            stale_s: defaults::jobs_stale_s(),
        }
    }
}

/// One `[[setup.field]]`: where a value comes from, when it applies and
/// how it reads. See README "SETUP rules" for every key.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetupField {
    /// SETUP row the value is drawn on, such as `ctx` or `spec`.
    pub row: String,
    /// Engines the rule applies to. Empty is every engine.
    #[serde(default)]
    pub engines: Vec<Backend>,
    /// Only for a launch command containing this text (ASCII case ignored).
    #[serde(default, rename = "match")]
    pub matches: Option<String>,
    /// `flag:-c,--ctx-size`, `env:NAME`, `json:--flag:key`, `live:name`,
    /// `engine:key`, `spec:dotted.path` or `name` (#54, #92). Absent: the
    /// field only ever shows its `default`.
    #[serde(default)]
    pub source: Option<String>,
    /// `number`, `token`, `quant`, `present`, `mib` or `text`. Required for
    /// `flag`, `env`, `json` and `spec` sources, `quant` for `name`; optional
    /// for `engine`; not allowed with `live`. `text` is only valid with
    /// `spec:` (#114).
    #[serde(default)]
    pub kind: Option<String>,
    /// Characters kept from a `text` value. Default 64, at most 96. An
    /// error on any other kind, and outside 1..=96.
    #[serde(default)]
    pub max_chars: Option<i64>,
    /// Text before the value: `kv` draws `kv q8_0`.
    #[serde(default)]
    pub label: Option<String>,
    /// Text right after the value: ` layers in RAM`.
    #[serde(default)]
    pub suffix: Option<String>,
    /// Separator before this item on its row. Default ` · `.
    #[serde(default)]
    pub sep: Option<String>,
    /// Value to the whole item's text, such as `0` to `full GPU`.
    #[serde(default)]
    pub map: BTreeMap<String, String>,
    /// The whole item's text when there is no value. Drawn dim.
    #[serde(default)]
    pub default: Option<String>,
    /// Drawn only when no earlier field of the same row drew anything, or
    /// with `group`, no earlier field of that group.
    #[serde(default)]
    pub fallback: bool,
    /// Names the fields a `fallback` stands in for, such as `prefix`.
    #[serde(default)]
    pub group: Option<String>,
    /// Position: rows sort by their lowest order and items within a row by
    /// theirs. Higher orders drop first when the block is short of room.
    /// Default 1000, after the built-in rows.
    #[serde(default = "defaults::setup_order")]
    pub order: u16,
}

mod defaults {
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    pub(super) fn grid_path() -> PathBuf {
        PathBuf::from(super::DEFAULT_GRID_PATH)
    }

    pub(super) fn tick_s() -> f64 {
        0.1
    }
    pub(super) fn cpu_window_s() -> f64 {
        1.0
    }
    pub(super) fn cpu_top_k() -> u32 {
        8
    }
    pub(super) fn enabled() -> bool {
        true
    }
    /// llama-swap's own default listen address.
    pub(super) fn url() -> String {
        "http://127.0.0.1:8080".to_owned()
    }
    pub(super) fn running_interval_s() -> f64 {
        0.5
    }
    pub(super) fn running_timeout_s() -> f64 {
        0.25
    }
    pub(super) fn metrics_interval_s() -> f64 {
        0.25
    }
    pub(super) fn metrics_timeout_s() -> f64 {
        0.2
    }
    pub(super) fn slots_interval_s() -> f64 {
        1.0
    }
    pub(super) fn slots_timeout_s() -> f64 {
        0.5
    }
    pub(super) fn slots_max_bytes() -> u64 {
        4_194_304
    }
    pub(super) fn activity_interval_s() -> f64 {
        2.0
    }
    pub(super) fn activity_timeout_s() -> f64 {
        0.25
    }
    pub(super) fn input_tail_chars() -> u32 {
        8192
    }
    pub(super) fn output_tail_chars() -> u32 {
        24_576
    }
    pub(super) fn max_name_chars() -> u32 {
        12
    }
    pub(super) fn aliases() -> BTreeMap<String, String> {
        BTreeMap::new()
    }
    pub(super) fn backends() -> BTreeMap<String, super::Backend> {
        BTreeMap::new()
    }
    pub(super) fn fps() -> u32 {
        10
    }
    pub(super) fn full_redraw_s() -> u64 {
        5
    }
    pub(super) fn gen_ceiling_tps() -> f64 {
        250.0
    }
    pub(super) fn disk_ceiling_bps() -> f64 {
        7e9
    }
    pub(super) fn prompt_ceiling_tps() -> f64 {
        1500.0
    }
    pub(super) fn chart_bucket_s() -> u64 {
        2
    }
    pub(super) fn show_text() -> bool {
        false
    }
    pub(super) fn ctx_history_h() -> u32 {
        6
    }
    pub(super) fn cpu_limit_w() -> f64 {
        230.0
    }
    pub(super) fn idle() -> super::IdleMode {
        super::IdleMode::Auto
    }
    pub(super) fn gpu_idle_w() -> f64 {
        30.0
    }
    pub(super) fn cpu_idle_w() -> f64 {
        25.0
    }
    pub(super) fn smooth_s() -> f64 {
        0.3
    }
    pub(super) fn nominal_frac() -> f64 {
        0.8
    }
    pub(super) fn setup_order() -> u16 {
        1000
    }
    pub(super) fn jobs_stale_s() -> u64 {
        180
    }
}

impl Default for Collector {
    fn default() -> Self {
        Self {
            tick_s: defaults::tick_s(),
            cpu_window_s: defaults::cpu_window_s(),
            cpu_top_k: defaults::cpu_top_k(),
        }
    }
}

impl Default for Llama {
    fn default() -> Self {
        Self {
            enabled: defaults::enabled(),
            url: defaults::url(),
            running_interval_s: defaults::running_interval_s(),
            running_timeout_s: defaults::running_timeout_s(),
            metrics_interval_s: defaults::metrics_interval_s(),
            metrics_timeout_s: defaults::metrics_timeout_s(),
            slots_interval_s: defaults::slots_interval_s(),
            slots_timeout_s: defaults::slots_timeout_s(),
            slots_max_bytes: defaults::slots_max_bytes(),
            activity_interval_s: defaults::activity_interval_s(),
            activity_timeout_s: defaults::activity_timeout_s(),
            input_tail_chars: defaults::input_tail_chars(),
            output_tail_chars: defaults::output_tail_chars(),
            backends: defaults::backends(),
        }
    }
}

impl Default for Models {
    fn default() -> Self {
        Self {
            max_name_chars: defaults::max_name_chars(),
            aliases: defaults::aliases(),
        }
    }
}

impl Default for Load {
    fn default() -> Self {
        Self {
            cpu_limit_w: defaults::cpu_limit_w(),
            idle: defaults::idle(),
            gpu_idle_w: defaults::gpu_idle_w(),
            cpu_idle_w: defaults::cpu_idle_w(),
            smooth_s: defaults::smooth_s(),
            nominal_frac: defaults::nominal_frac(),
        }
    }
}

impl Default for Tty {
    fn default() -> Self {
        Self {
            fps: defaults::fps(),
            full_redraw_s: defaults::full_redraw_s(),
            gen_ceiling_tps: defaults::gen_ceiling_tps(),
            prompt_ceiling_tps: defaults::prompt_ceiling_tps(),
            chart_bucket_s: defaults::chart_bucket_s(),
            chart_glyphs: ChartGlyphs::default(),
            bar_segments: false,
            show_text: defaults::show_text(),
            prompt_view: PromptView::default(),
            ctx_history_h: defaults::ctx_history_h(),
            blank_min: 0,
            sleep_min: 0,
            font: TtyFont::default(),
            size: None,
            palette: Palette::default(),
            disk_ceiling_bps: defaults::disk_ceiling_bps(),
            net_ceiling_bps: None,
        }
    }
}

impl Config {
    /// Read TOML at `path`. Does not validate and does not return a [`ValidWatchConfig`].
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|source| ConfigError::Read {
            path: path.to_path_buf(),
            source,
        })?;
        toml::from_str(&text).map_err(|source| ConfigError::Parse {
            path: path.to_path_buf(),
            summary: parse_summary(&text, &source),
        })
    }

    /// Parse TOML text. Does not validate and has no path to report.
    pub fn from_toml(text: &str) -> Result<Self, toml::de::Error> {
        toml::from_str(text)
    }

    /// Read `path` and validate it. This is the only constructor of [`ValidWatchConfig`].
    ///
    /// `nproc` is the logical CPU count from the caller.
    pub fn load_validated(
        path: impl AsRef<Path>,
        nproc: u32,
    ) -> Result<ValidWatchConfig, ConfigError> {
        let path = path.as_ref();
        let config = Self::load(path)?;
        config
            .validate(nproc)
            .map_err(|source| ConfigError::Invalid {
                path: path.to_path_buf(),
                source,
            })?;
        Ok(ValidWatchConfig { config })
    }

    /// Enforce every watcher limit. Does not build a [`ValidWatchConfig`].
    ///
    /// `nproc` is the logical CPU count from the caller. This function does not
    /// read the host.
    pub fn validate(&self, nproc: u32) -> Result<(), InvalidWatchConfig> {
        self.gpu.validate()?;
        let tick_s = self.collector.tick_s;
        if !(0.05..=1.0).contains(&tick_s) {
            return Err(InvalidWatchConfig::TickS { tick_s });
        }
        let cpu_window_s = self.collector.cpu_window_s;
        if !(tick_s..=5.0).contains(&cpu_window_s) {
            return Err(InvalidWatchConfig::CpuWindow {
                cpu_window_s,
                tick_s,
            });
        }
        let cpu_top_k = self.collector.cpu_top_k;
        if !(1..=nproc).contains(&cpu_top_k) {
            return Err(InvalidWatchConfig::CpuTopK { cpu_top_k, nproc });
        }
        if let Err(reason) = llama_url_reason(&self.llama.url) {
            return Err(InvalidWatchConfig::LlamaUrl {
                url: self.llama.url.clone(),
                reason,
            });
        }
        let slots_interval_s = self.llama.slots_interval_s;
        if !(0.5..=10.0).contains(&slots_interval_s) {
            return Err(InvalidWatchConfig::SlotsInterval { slots_interval_s });
        }
        // 0.1..=60 keeps every poll period inside what Duration::from_secs_f64 accepts.
        // slots_interval_s is the tighter 0.5..=10 subset of that range.
        for (field, interval_s) in [
            ("running", self.llama.running_interval_s),
            ("metrics", self.llama.metrics_interval_s),
            ("activity", self.llama.activity_interval_s),
        ] {
            if !(0.1..=60.0).contains(&interval_s) {
                return Err(InvalidWatchConfig::PollInterval { field, interval_s });
            }
        }
        for (field, timeout_s, interval_s) in [
            (
                "running",
                self.llama.running_timeout_s,
                self.llama.running_interval_s,
            ),
            (
                "metrics",
                self.llama.metrics_timeout_s,
                self.llama.metrics_interval_s,
            ),
            (
                "slots",
                self.llama.slots_timeout_s,
                self.llama.slots_interval_s,
            ),
            (
                "activity",
                self.llama.activity_timeout_s,
                self.llama.activity_interval_s,
            ),
        ] {
            if !(timeout_s.is_finite()
                && interval_s.is_finite()
                && timeout_s > 0.0
                && timeout_s < interval_s)
            {
                return Err(InvalidWatchConfig::Timeout {
                    field,
                    timeout_s,
                    interval_s,
                });
            }
        }
        let slots_max_bytes = self.llama.slots_max_bytes;
        if slots_max_bytes > MAX_SLOTS_BYTES {
            return Err(InvalidWatchConfig::SlotsMaxBytes { slots_max_bytes });
        }
        let input_tail_chars = self.llama.input_tail_chars;
        if !(256..=32768).contains(&input_tail_chars) {
            return Err(InvalidWatchConfig::InputTail { input_tail_chars });
        }
        let output_tail_chars = self.llama.output_tail_chars;
        if !(256..=32768).contains(&output_tail_chars) {
            return Err(InvalidWatchConfig::OutputTail { output_tail_chars });
        }
        if self.llama.backends.len() > MAX_ALIASES {
            return Err(InvalidWatchConfig::BackendCount {
                count: self.llama.backends.len(),
            });
        }
        if self.models.aliases.len() > MAX_ALIASES {
            return Err(InvalidWatchConfig::AliasCount {
                count: self.models.aliases.len(),
            });
        }
        for value in self.models.aliases.values() {
            let chars = value.chars().count();
            if chars > MAX_ALIAS_VALUE_CHARS {
                return Err(InvalidWatchConfig::AliasValue { chars });
            }
        }
        let max_name_chars = self.models.max_name_chars;
        if !(2..=12).contains(&max_name_chars) {
            return Err(InvalidWatchConfig::MaxNameChars { max_name_chars });
        }
        let fps = self.tty.fps;
        if !(1..=20).contains(&fps) {
            return Err(InvalidWatchConfig::Fps { fps });
        }
        let full_redraw_s = self.tty.full_redraw_s;
        if full_redraw_s < 1 {
            return Err(InvalidWatchConfig::FullRedraw { full_redraw_s });
        }
        let gen_ceiling_tps = self.tty.gen_ceiling_tps;
        if !gen_ceiling_tps.is_finite()
            || gen_ceiling_tps <= 0.0
            || gen_ceiling_tps > MAX_RATE_CEILING_TPS
        {
            return Err(InvalidWatchConfig::GenCeiling { gen_ceiling_tps });
        }
        let prompt_ceiling_tps = self.tty.prompt_ceiling_tps;
        if !prompt_ceiling_tps.is_finite()
            || prompt_ceiling_tps <= 0.0
            || prompt_ceiling_tps > MAX_RATE_CEILING_TPS
        {
            return Err(InvalidWatchConfig::PromptCeiling { prompt_ceiling_tps });
        }
        for (field, bps) in [
            ("disk_ceiling_bps", Some(self.tty.disk_ceiling_bps)),
            ("net_ceiling_bps", self.tty.net_ceiling_bps),
        ] {
            if let Some(bps) = bps
                && (!bps.is_finite() || !(1e6..=1e12).contains(&bps))
            {
                return Err(InvalidWatchConfig::RateCeiling { field, bps });
            }
        }
        let chart_bucket_s = self.tty.chart_bucket_s;
        if !(1..=60).contains(&chart_bucket_s) {
            return Err(InvalidWatchConfig::ChartBucket { chart_bucket_s });
        }
        let ctx_history_h = self.tty.ctx_history_h;
        if !(1..=24).contains(&ctx_history_h) {
            return Err(InvalidWatchConfig::CtxHistory { ctx_history_h });
        }
        let blank_min = self.tty.blank_min;
        if blank_min > 60 {
            return Err(InvalidWatchConfig::BlankMin { blank_min });
        }
        let sleep_min = self.tty.sleep_min;
        if sleep_min > 60 || (sleep_min != 0 && (blank_min == 0 || sleep_min <= blank_min)) {
            return Err(InvalidWatchConfig::SleepMin {
                sleep_min,
                blank_min,
            });
        }
        if let Some(size) = self.tty.size
            && !size.allowed()
        {
            return Err(InvalidWatchConfig::TtySize {
                cols: size.cols,
                rows: size.rows,
            });
        }
        if let Some(size) = self.grid.size
            && !size.allowed()
        {
            return Err(InvalidWatchConfig::GridSize {
                cols: size.cols,
                rows: size.rows,
            });
        }
        let smooth_s = self.load.smooth_s;
        if !smooth_s.is_finite() || !(0.0..=5.0).contains(&smooth_s) {
            return Err(InvalidWatchConfig::SmoothS { smooth_s });
        }
        let nominal_frac = self.load.nominal_frac;
        if !nominal_frac.is_finite() || !(0.5..=1.0).contains(&nominal_frac) {
            return Err(InvalidWatchConfig::NominalFrac { nominal_frac });
        }
        let cpu_limit_w = self.load.cpu_limit_w;
        if !cpu_limit_w.is_finite() || cpu_limit_w <= 0.0 {
            return Err(InvalidWatchConfig::CpuLimit { cpu_limit_w });
        }
        for (field, watts) in [
            ("gpu_idle_w", self.load.gpu_idle_w),
            ("cpu_idle_w", self.load.cpu_idle_w),
        ] {
            if !watts.is_finite() || watts < 0.0 {
                return Err(InvalidWatchConfig::IdleWatts { field, watts });
            }
        }
        if self.load.cpu_idle_w >= nominal_frac * cpu_limit_w {
            return Err(InvalidWatchConfig::IdleWatts {
                field: "cpu_idle_w",
                watts: self.load.cpu_idle_w,
            });
        }
        self.grid
            .validate()
            .map_err(|reason| InvalidWatchConfig::GridPath {
                path: self.grid.path.clone(),
                reason,
            })?;
        self.fans
            .validate()
            .map_err(|reason| InvalidWatchConfig::Fans { reason })?;
        self.temps
            .validate()
            .map_err(|reason| InvalidWatchConfig::Temps { reason })?;
        if let Some(dir) = &self.setup.specs_dir {
            specs_dir_ok(dir).map_err(|reason| InvalidWatchConfig::SpecsDir { reason })?;
        }
        crate::setup_rules::Rules::compile(&self.setup)
            .map_err(|(field, reason)| InvalidWatchConfig::Setup { field, reason })?;
        if let Some(dir) = &self.jobs.dir {
            specs_dir_ok(dir).map_err(|reason| InvalidWatchConfig::JobsDir { reason })?;
        }
        if !(JOBS_STALE_MIN..=JOBS_STALE_MAX).contains(&self.jobs.stale_s) {
            return Err(InvalidWatchConfig::JobsStale {
                stale_s: self.jobs.stale_s,
            });
        }
        Ok(())
    }
}

/// Longest `specs_dir`, in bytes. Long enough for a temp dir under this
/// worktree; short enough that a config cannot name an absurd path.
const MAX_SPECS_DIR: usize = 4096;
/// `[jobs] stale_s` inclusive bounds.
const JOBS_STALE_MIN: u64 = 10;
const JOBS_STALE_MAX: u64 = 3600;

/// `specs_dir` is an absolute path with no `.` or `..` component. It is
/// not opened: a missing directory is a read error later, not a bad config.
fn specs_dir_ok(dir: &Path) -> Result<(), String> {
    let text = dir
        .to_str()
        .ok_or_else(|| "must be valid UTF-8".to_owned())?;
    if text.is_empty() || text.len() > MAX_SPECS_DIR {
        return Err(format!("must be 1..={MAX_SPECS_DIR} bytes"));
    }
    if text.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7f) {
        return Err("must not contain a control character".to_owned());
    }
    if !dir.is_absolute() {
        return Err("must be an absolute path".to_owned());
    }
    // `Path::components` omits a mid-path `.` (it only yields `CurDir` as a
    // prefix) and still yields `..`. Split the text so both are rejected.
    if text.split('/').any(|part| part == "." || part == "..") {
        return Err("must not contain . or ..".to_owned());
    }
    Ok(())
}

const MAX_RATE_CEILING_TPS: f64 = 100_000.0;
const MAX_ALIASES: usize = 32;
const MAX_ALIAS_VALUE_CHARS: usize = 64;

const MAX_SLOTS_BYTES: u64 = 16 * 1024 * 1024;

const URL_ORIGIN: &str = "must be http:// with a loopback IP literal host";
const URL_PATH: &str = "no path allowed";

/// `Ok(())` for `http://` plus a loopback IP literal and an optional port.
/// A path, query, or fragment is [`URL_PATH`]. Anything else is [`URL_ORIGIN`].
fn llama_url_reason(url: &str) -> Result<(), &'static str> {
    let Some(rest) = url.strip_prefix("http://") else {
        return Err(URL_ORIGIN);
    };
    if rest.is_empty()
        || !rest.is_ascii()
        || rest
            .bytes()
            .any(|byte| byte.is_ascii_whitespace() || byte < 0x20)
    {
        return Err(URL_ORIGIN);
    }
    let Some((host, rest)) = split_host(rest) else {
        return Err(URL_ORIGIN);
    };
    let Ok(ip) = host.parse::<IpAddr>() else {
        return Err(URL_ORIGIN);
    };
    if !ip.is_loopback() {
        return Err(URL_ORIGIN);
    }
    let Some(after_port) = split_port(rest) else {
        return Err(URL_ORIGIN);
    };
    if after_port.is_empty() {
        Ok(())
    } else {
        Err(URL_PATH)
    }
}

fn split_host(rest: &str) -> Option<(&str, &str)> {
    if let Some(inner) = rest.strip_prefix('[') {
        let end = inner.find(']')?;
        let host = &inner[..end];
        if host.is_empty() {
            return None;
        }
        return Some((host, &inner[end + 1..]));
    }
    let end = rest.find([':', '/', '?', '#', '@']).unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    Some((&rest[..end], &rest[end..]))
}

/// Returns the suffix after a valid port. No colon means the whole `rest` is the suffix.
fn split_port(rest: &str) -> Option<&str> {
    let Some(after_colon) = rest.strip_prefix(':') else {
        return Some(rest);
    };
    let end = after_colon
        .find(['/', '?', '#'])
        .unwrap_or(after_colon.len());
    let port = &after_colon[..end];
    if port.is_empty() || !port.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let value: u32 = port.parse().ok()?;
    if (1..=65535).contains(&value) {
        Some(&after_colon[end..])
    } else {
        None
    }
}

/// A [`Config`] that has passed [`Config::validate`].
///
/// The inner field is private. [`Config::load_validated`] is the only constructor.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidWatchConfig {
    config: Config,
}

impl ValidWatchConfig {
    /// The same config with `tty.show_text = false` (`run --no-text`).
    ///
    /// Turning text off cannot break a limit, so the result stays validated.
    #[must_use]
    pub fn with_text_off(mut self) -> Self {
        self.config.tty.show_text = false;
        self
    }
}

impl std::ops::Deref for ValidWatchConfig {
    type Target = Config;

    fn deref(&self) -> &Self::Target {
        &self.config
    }
}
