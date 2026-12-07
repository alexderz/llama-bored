//! Snapshot v1, the watcher-to-writer contract.
//!
//! The writer accepts bytes only through [`parse_validated`]: the size cap,
//! then the parse, then [`validate`]. [`from_bytes`] parses without those
//! rules and is crate-private.
//!
//! # Compatibility
//!
//! A reader ignores fields it does not know, within the same [`SCHEMA`]
//! number. A newer watcher may add an optional field to schema 1, and an
//! older kraken-lcd, llama-light or llama-metrics still accepts the file and
//! simply does not see it (#12; before 0.2 every unknown field was a reject,
//! which took old readers down on an upgrade). Known fields keep every check:
//! the exact `schema`, [`MAX_BYTES`] before the parse, types, ranges, and
//! the name and token allowlists in [`validate`]. An unknown field's value is
//! dropped at the parse, so it reaches no display and no export. A change
//! that an older reader must not misread (a renamed field, a new meaning, a
//! tighter range the old reader would not enforce) needs a new schema number.
//!
//! 0.5 (#71) stays on schema 1. It adds the llama-swap id, the engine
//! version, the request cap and the per-model [`CountersWire`]. It fills
//! `running`, `queued`, `kv_fill` and the engine's speculative token
//! counters for llama.cpp too: the same quantities as before, from one
//! more engine, so an older reader that sees them reads them right. It
//! stops sending the window means (`cache_hit`, the engine's `spec_len`,
//! latency means and tok/s) and `slots_busy`, which llama-metrics replaced
//! with counters; every one was optional, so an older reader just does not
//! see them, and this reader ignores them from an older watcher.
//!
//! #74 adds `temps`, every hwmon temperature the watcher shows, as compact
//! `{"c": chip, "s": sensor, "t": tenths of a degree}` rows, at most
//! [`MAX_TEMPS`], and `fan_rows`, fans from any hwmon chip as `{"c": chip,
//! "n": channel, "l": label, "r": rpm, "p": pwm 0..=255}`, at most
//! [`MAX_FAN_ROWS`]. Both additive on schema 1. `fan_rows` replaces `fans`
//! on the way out, because two chips may both have a `fan1` and an older
//! reader refuses a repeated `fans` channel; an older llama-metrics just
//! sees no fans. This reader still reads `fans` from an older watcher.
//! Both lists are ordered by importance, and the watcher drops rows from
//! their ends (temperatures first) when a snapshot would pass
//! [`MAX_BYTES`] (only a pathological worst case does), so the cap holds.
//!
//! #79 adds each model's `kv`, the KV cache across all its sessions, as a
//! compact [`KvWire`] (`{"u": used, "t": capacity, "c": cached, "s":
//! sessions, "h": shared pool, "a": approximate}`), additive on schema 1.
//! It also redefines `kv_fill` as used / capacity where both are known,
//! the engine's own ratio otherwise: the same quantity, now from every
//! engine that reports tokens, so an older reader reads it right.

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use crate::backend::{Backend, MAX_ENGINE_LATENCY_S, MAX_ENGINE_TPS, MAX_REQS, MAX_SPEC_LEN};
pub use crate::detail::{MAX_FULL_NAME_CHARS, ModelDetail};

/// Wire schema version this crate reads and writes.
pub const SCHEMA: u8 = 1;
/// Largest snapshot accepted before parsing. 32 KiB since #84 (16 KiB
/// before): every reader takes it from here, so they move together.
pub const MAX_BYTES: usize = 32 * 1024;
/// Top of `host.activity_pct`. 100 is nominal sustained load; the watcher
/// pins spikes at this value. Every other percent tops out at 100.
pub const ACTIVITY_MAX_PCT: f32 = 125.0;
/// Most models a snapshot may carry.
pub const MAX_MODELS: usize = 8;
/// Cheap length pre-check, in Unicode scalars.
///
/// The real limit is [`CANONICAL_NAME_CHARS`] (12), and that count includes
/// the trailing `…`. A 13-scalar name fails the canonical check.
pub const MAX_NAME_CHARS: usize = 13;
/// Directory of the published snapshot. Not configurable.
pub const SNAPSHOT_DIR: &str = "/run/llama-watch";
/// Path of the published snapshot. Not configurable.
pub const SNAPSHOT_PATH: &str = "/run/llama-watch/snapshot.json";

/// Top of every watts field (GPU, GPU limit, CPU socket).
pub const MAX_WATTS: f32 = 5000.0;
/// Top of every byte-count field (VRAM, system memory): 1 PiB.
pub const MAX_MEM_BYTES: u64 = 1 << 50;
/// Largest disk or network rate on the wire, bytes/s.
pub const MAX_BPS: f32 = 1.0e12;
/// Most slots a model may report.
pub const MAX_SLOTS: u16 = 1024;
/// Most fans a snapshot may carry (`[fans] channels` allows 8).
pub const MAX_FANS: usize = 8;
/// Highest fan channel number (`[fans] channels` are 1..=16).
pub const MAX_FAN_CHANNEL: u8 = 16;
/// Longest fan label, in characters (`[fans] labels`).
pub const MAX_FAN_LABEL_CHARS: usize = 10;
/// Top of a fan's rpm.
pub const MAX_FAN_RPM: u32 = 100_000;
/// Top of a source's last poll latency, seconds.
pub const MAX_LATENCY_S: f32 = 600.0;
/// Most per-slot context rows one snapshot carries, across every model
/// (#10). Keeps the worst case under [`MAX_BYTES`]; the watcher sends the
/// first models' lowest slots and drops the rest.
pub const MAX_SLOT_CTX: usize = 32;
/// Top of a slot's context tokens (#10).
pub const MAX_CTX_TOKENS: u64 = u32::MAX as u64;
/// Most suspected-load rows one snapshot carries (#70).
pub const MAX_SUSPECTED_LOADS: usize = 8;
/// Most `fan_rows` one snapshot carries (#74).
pub const MAX_FAN_ROWS: usize = 16;
/// Maximum individual GPU rows.
pub const MAX_GPUS: usize = 16;
/// Maximum GPU label length in characters.
pub const MAX_GPU_LABEL_CHARS: usize = 128;

/// Most temperature rows one snapshot carries (#74).
pub const MAX_TEMPS: usize = 32;
/// Longest temperature chip name, in characters: `[a-z0-9_.-]`.
pub const MAX_TEMP_CHIP_CHARS: usize = 24;
/// Longest temperature sensor name, in characters: printable ASCII.
pub const MAX_TEMP_SENSOR_CHARS: usize = 24;
/// Range of a temperature row, tenths of a degree: −20..=150 °C, as every
/// other temperature on the wire.
pub const TEMP_TENTHS: std::ops::RangeInclusive<i16> = -200..=1500;

/// Top of every [`KvWire`] token count (#79).
pub const MAX_KV_TOKENS: u64 = u32::MAX as u64;

/// Top of every [`CountersWire`] number: 2^53 − 1, the largest integer a
/// Prometheus sample (a float) carries exactly. The watcher never writes
/// more (#71).
pub const MAX_COUNTER: u64 = (1 << 53) - 1;

/// Canonical model-name width, including the trailing `…`.
///
/// [`MAX_NAME_CHARS`] is only a cheap length pre-check. A name that
/// [`crate::names::sanitize_wire`] emits is at most this long.
pub const CANONICAL_NAME_CHARS: usize = 12;

/// Why a buffer was not accepted as a v1 snapshot.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum WireError {
    /// `bytes.len()` is greater than [`MAX_BYTES`].
    #[error("snapshot length {len} exceeds the maximum")]
    TooLong {
        /// Length of the rejected buffer.
        len: usize,
    },
    /// The bytes are not a snapshot object.
    #[error("snapshot JSON is not a v1 object")]
    Parse,
    /// `schema` is not [`SCHEMA`].
    #[error("snapshot schema is not 1")]
    Schema,
    /// A percent or temperature is non-finite or outside its range.
    #[error("snapshot field {field} is out of range")]
    OutOfRange {
        /// Static host field name.
        field: &'static str,
    },
    /// `ai.models` has more than [`MAX_MODELS`] entries.
    #[error("snapshot has more than 8 models")]
    TooManyModels,
    /// Models are present while `ai.state` is not `loaded`.
    #[error("snapshot models must be empty unless state is loaded")]
    ModelsNotLoaded,
    /// A model name is empty, too long, or not canonical.
    #[error("snapshot model name is not canonical")]
    Name,
    /// A model's `running`, `queued`, `max_running` or `inflight` is above
    /// [`MAX_REQS`], its `kv_fill` is non-finite or outside 0..=1, its
    /// engine numbers are out of range ([`EngineWire::is_valid`]), its
    /// cached prompt tokens exceed its prompt tokens, a counter is above
    /// [`MAX_COUNTER`] (#71), or a slot context row is out of range,
    /// repeated, or past [`MAX_SLOT_CTX`] (#10). Also a suspected-load row
    /// that is repeated, zero, or past [`MAX_SUSPECTED_LOADS`] (#70), and
    /// a [`KvWire`] out of range (#79, [`KvWire::is_valid`]).
    #[error("snapshot model gauge is out of range")]
    Gauge,
    /// A full name or llama-swap id is not canonical, or a detail or
    /// version token is not allowlisted.
    #[error("snapshot model detail is not canonical")]
    Detail,
    /// More than [`MAX_FANS`] fans, a repeated or out-of-range channel, a
    /// label that is not short printable ASCII, or an rpm or pwm out of range.
    #[error("snapshot fan is out of range")]
    Fan,
    /// More than [`MAX_TEMPS`] temperature rows, a chip or sensor name that
    /// is empty, too long or has a refused character, a repeated
    /// chip and sensor pair, or a value outside [`TEMP_TENTHS`] (#74).
    #[error("snapshot temperature is out of range")]
    Temp,
    /// More than [`MAX_FAN_ROWS`] fan rows, a chip that is not a
    /// [`is_temp_chip`] name, a channel outside 1..=[`MAX_FAN_CHANNEL`], a
    /// repeated chip and channel, a label that is not short printable
    /// ASCII, or an rpm above [`MAX_FAN_RPM`] (#74).
    #[error("snapshot fan row is out of range")]
    FanRow,
    /// The snapshot could not be encoded. Not signalled by an empty buffer.
    #[error("snapshot could not be encoded")]
    Encode,
}

/// Validated snapshot v1. Produced by [`parse_validated`].
pub type SnapshotV1 = WireSnapshot;

/// One published sample.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WireSnapshot {
    /// Must be [`SCHEMA`].
    pub schema: u8,
    /// Random at watcher start.
    pub run_id: u64,
    /// Plus one per publish within [`Self::run_id`].
    pub seq: u64,
    /// `CLOCK_MONOTONIC` at sample time, in nanoseconds.
    pub t_mono_ns: u64,
    /// Wall clock in milliseconds. Logs only.
    pub t_wall_ms: u64,
    /// Host telemetry. `None` means that source failed.
    pub host: Host,
    /// Individual GPUs, omitted for legacy or unavailable data.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpus: Vec<GpuWire>,
    /// llama-swap state and display names.
    pub ai: Ai,
    /// Decoded-token counter.
    pub tokens: Tokens,
    /// Fan speeds when `[fans]` is on (#11). Omitted when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fans: Vec<FanWire>,
    /// Fans from any hwmon chip (#74), in FANS panel order. Omitted when
    /// empty, and by an older watcher, which sends `fans`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fan_rows: Vec<FanRowWire>,
    /// Every temperature tty11's TEMPS panel shows (#74), most important
    /// first. Omitted when empty, and by an older watcher.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub temps: Vec<TempWire>,
    /// Source health, the tty health line (#11). Omitted by an older watcher.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sources: Option<Sources>,
    /// Model loads the watcher suspects its own llama-swap reads caused
    /// this run (#70), per llama-swap model id. Omitted when there were
    /// none, and by an older watcher.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub suspected_loads: Vec<SuspectedLoadWire>,
}

/// One model's suspected-load counter (#70).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuspectedLoadWire {
    /// The llama-swap model id, sanitised like a full name.
    pub model: String,
    /// Suspected loads since the watcher started; at least 1.
    pub count: u64,
}

/// Longest thermal/effort source label on [`Host`].
pub const MAX_SOURCE_LABEL_CHARS: usize = 24;
/// Upper bound on `host.energy_wh` (1 billion Wh).
pub const MAX_ENERGY_WH: f64 = 1.0e9;
/// Upper bound on GPU core clock, MHz.
pub const MAX_SM_MHZ: u32 = 20_000;
/// Upper bound on GPU memory clock, MHz.
pub const MAX_MEM_MHZ: u32 = 50_000;

/// One physical GPU; host GPU fields remain the legacy primary device.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuWire {
    /// Unique device index.
    pub index: u32,
    /// Stable device UUID.
    pub uuid: String,
    /// PCI bus address, if reported.
    #[serde(default)]
    pub pci: String,
    /// Short user-facing label.
    #[serde(default)]
    pub label: String,
    /// Human-readable device name.
    pub name: String,
    /// Utilisation, percent.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub gpu_pct: Option<f32>,
    /// Memory controller bandwidth utilisation, percent (NVML).
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub mem_util_pct: Option<f32>,
    /// Temperature, Celsius.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub gpu_c: Option<f32>,
    /// Memory-junction temperature, Celsius, when exposed.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub mem_temp_c: Option<f32>,
    /// Power draw, watts.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub gpu_w: Option<f32>,
    /// Power limit, watts.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub gpu_limit_w: Option<f32>,
    /// Used device memory, bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_used_bytes: Option<u64>,
    /// Total device memory, bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_total_bytes: Option<u64>,
    /// Graphics/SM clock, MHz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm_mhz: Option<u32>,
    /// Memory clock, MHz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mem_mhz: Option<u32>,
    /// Card fan speed, percent 0..=100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fan_pct: Option<u8>,
    /// Active NVML clock throttle reason bitmask (0 = not throttled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub throttle_bits: Option<u64>,
}

/// Host numbers. Percents are 0..=100, except `activity_pct` and `thermal_pct`,
/// which are 0..=[`ACTIVITY_MAX_PCT`]. Temperatures are −20..=150 °C.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Host {
    /// Composite load percent: `max(gpu, cpu_topk)`.
    #[serde(with = "finite_f32")]
    pub load_pct: Option<f32>,
    /// Power-weighted activity percent, 0..=[`ACTIVITY_MAX_PCT`]. 100 is the
    /// nominal sustained ceiling; spikes read above it. Omitted by an older watcher.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub activity_pct: Option<f32>,
    /// Mean CPU percent.
    #[serde(with = "finite_f32")]
    pub cpu_pct: Option<f32>,
    /// Mean of the busiest CPUs, percent.
    #[serde(with = "finite_f32")]
    pub cpu_topk_pct: Option<f32>,
    /// GPU utilisation percent.
    #[serde(with = "finite_f32")]
    pub gpu_pct: Option<f32>,
    /// Memory percent.
    #[serde(with = "finite_f32")]
    pub mem_pct: Option<f32>,
    /// Coolant temperature, °C.
    #[serde(with = "finite_f32")]
    pub coolant_c: Option<f32>,
    /// CPU temperature, °C.
    #[serde(with = "finite_f32")]
    pub cpu_c: Option<f32>,
    /// GPU temperature, °C.
    #[serde(with = "finite_f32")]
    pub gpu_c: Option<f32>,
    /// GPU power draw, watts, 0..=[`MAX_WATTS`] (#11). Every field below is
    /// optional on schema v1 and omitted when unknown.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub gpu_w: Option<f32>,
    /// GPU enforced power limit, watts.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub gpu_limit_w: Option<f32>,
    /// CPU socket power, watts.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub cpu_w: Option<f32>,
    /// VRAM in use, bytes, at most [`MAX_MEM_BYTES`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_used_bytes: Option<u64>,
    /// VRAM total, bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_total_bytes: Option<u64>,
    /// System memory in use (`MemTotal - MemAvailable`), bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mem_used_bytes: Option<u64>,
    /// System memory total, bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mem_total_bytes: Option<u64>,

    /// Whole-disk read bytes/s. Omitted when the rate is not known yet.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub disk_read_bps: Option<f32>,
    /// Whole-disk write bytes/s.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub disk_write_bps: Option<f32>,
    /// Physical-interface receive bytes/s.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub net_rx_bps: Option<f32>,
    /// Physical-interface transmit bytes/s.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub net_tx_bps: Option<f32>,
    /// IO PSI `some` avg10, percent.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub io_psi_pct: Option<f32>,
    /// Memory PSI `some` avg10, percent.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub mem_psi_pct: Option<f32>,
    /// CPU PSI `some` avg10, percent.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub cpu_psi_pct: Option<f32>,
    /// Swap in use, bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swap_used_bytes: Option<u64>,
    /// Swap total, bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swap_total_bytes: Option<u64>,
    /// Normalized hottest thermal strain across sensors, 0..=[`ACTIVITY_MAX_PCT`].
    /// 100 is sustained heavy heat; 125 is blazing peak.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub thermal_pct: Option<f32>,
    /// Short printable ASCII label naming the sensor setting `thermal_pct`
    /// (for example `"3090 76C"` or `"NV0 73C"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal_source: Option<String>,
    /// Raw hottest temperature across tracked sensors, °C.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub hottest_c: Option<f32>,
    /// Per-device busiest compute/bandwidth/power effort, 0..=100.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub effort_pct: Option<f32>,
    /// Short printable ASCII label naming the bottleneck setting `effort_pct`
    /// (for example `"3090 SM"`, `"3090 MEM"`, `"CPU"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort_source: Option<String>,
    /// Monotonic session energy integrated since watcher start, Watt-hours.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_wh: Option<f64>,
}

/// llama-swap state and the models to draw.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ai {
    /// Reachability.
    pub state: AiWire,
    /// Empty unless [`Self::state`] is [`AiWire::Loaded`].
    pub models: Vec<ModelWire>,
}

/// llama-swap reachability on the wire.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AiWire {
    /// llama-swap could not be read.
    Down,
    /// Reachable, nothing loaded.
    Idle,
    /// One or more models loaded.
    Loaded,
}

/// One display name and its upstream state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelWire {
    /// Canonical display name. See [`validate`].
    pub name: String,
    /// Upstream lifecycle word.
    pub state: ModelState,
    /// The llama-swap model id, sanitised like a full name (#71): the
    /// stable key llama-metrics labels the model's series with. Omitted by
    /// an older watcher.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// The engine's version, a detail token, when the engine reports one
    /// (Strata, #71).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Untruncated display name, at most [`MAX_FULL_NAME_CHARS`]. Omitted
    /// by an older watcher and when it equals [`Self::name`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_name: Option<String>,
    /// Tuning detail from the launch command. Omitted by an older watcher.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<ModelDetail>,
    /// Server kind (T72). Omitted by an older watcher; absent reads as llama.cpp.
    /// A word this reader does not know reads as [`Backend::OpenAi`], so a
    /// newer watcher's backend never rejects the snapshot.
    #[serde(
        default,
        deserialize_with = "Backend::deserialize_lenient",
        skip_serializing_if = "Option::is_none"
    )]
    pub backend: Option<Backend>,
    /// Requests running now, at most [`MAX_REQS`]. From the engine's
    /// `/metrics`; llama.cpp's `requests_processing` since 0.5 (#71).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub running: Option<u16>,
    /// Requests waiting, at most [`MAX_REQS`]; llama.cpp's
    /// `requests_deferred` since 0.5 (#71).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queued: Option<u16>,
    /// KV cache fill 0..=1: [`KvWire`]'s used / capacity where both are
    /// known (#79), else the engine's own ratio.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub kv_fill: Option<f32>,
    /// llama.cpp slots the server has, at most [`MAX_SLOTS`] (#11).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slots_total: Option<u16>,
    /// Most requests an engine without `/slots` runs at once, from its
    /// launch command (`--max-num-seqs`, `--max-running-requests`; Strata
    /// is 1), at most [`MAX_REQS`] (#71).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_running: Option<u16>,
    /// Requests llama-swap has in flight for the model, from its
    /// `/api/events` while llama-watch reads that stream (#80: while a
    /// vLLM or SGLang model is loaded), at most [`MAX_REQS`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inflight: Option<u16>,
    /// Prompt tokens of the model's finished requests since the watcher
    /// started, cached ones included (#10). A counter: it restarts with the
    /// watcher. Omitted when not measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    /// Of [`Self::prompt_tokens`], the tokens served from the prompt cache
    /// (#10). Never above it, and absent without it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cached_tokens: Option<u64>,
    /// llama.cpp per-slot context (#10). At most [`MAX_SLOT_CTX`] rows in
    /// the whole snapshot. Omitted when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slot_ctx: Vec<SlotCtxWire>,
    /// Engine numbers (#31): speculative decoding, preemptions, sleep.
    /// llama.cpp's speculative token counters come from llama-swap's
    /// activity rows (#71). Omitted when none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<EngineWire>,
    /// Counters since the watcher started that every engine fills where
    /// it can (#71). Omitted when none, and by an older watcher.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counters: Option<CountersWire>,
    /// The KV cache across all sessions, and its capacity (#79). Omitted
    /// when the engine reports none, and by an older watcher.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv: Option<KvWire>,
}

/// A model's KV cache across all its sessions (#79), with compact keys:
/// eight of these ride in the worst-case snapshot. Tokens are at most
/// [`MAX_KV_TOKENS`], sessions at most [`MAX_REQS`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvWire {
    /// Tokens held for live sessions. Never above [`Self::capacity`].
    #[serde(rename = "u", default, skip_serializing_if = "Option::is_none")]
    pub used: Option<u64>,
    /// Tokens the cache can hold.
    #[serde(rename = "t", default, skip_serializing_if = "Option::is_none")]
    pub capacity: Option<u64>,
    /// Tokens kept only as reusable cache (SGLang's radix cache), not part
    /// of [`Self::used`]. Never above [`Self::capacity`].
    #[serde(rename = "c", default, skip_serializing_if = "Option::is_none")]
    pub cached: Option<u64>,
    /// Sessions holding KV: slots with tokens, else running requests.
    #[serde(rename = "s", default, skip_serializing_if = "Option::is_none")]
    pub sessions: Option<u16>,
    /// llama.cpp: every slot shares one pool (`--kv-unified`).
    #[serde(rename = "h", default, skip_serializing_if = "Option::is_none")]
    pub unified: Option<bool>,
    /// [`Self::used`] comes from a block-rounded ratio (vLLM). Omitted
    /// when false.
    #[serde(rename = "a", default, skip_serializing_if = "is_false")]
    pub approx: bool,
}

impl KvWire {
    /// True when every token count is at most [`MAX_KV_TOKENS`], sessions
    /// at most [`MAX_REQS`], and neither used nor cached tokens exceed a
    /// known capacity.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        let within = |n: Option<u64>| n.is_none_or(|n| n <= MAX_KV_TOKENS);
        let fits = |n: Option<u64>| match (n, self.capacity) {
            (Some(n), Some(capacity)) => n <= capacity,
            _ => true,
        };
        within(self.used)
            && within(self.capacity)
            && within(self.cached)
            && fits(self.used)
            && fits(self.cached)
            && self.sessions.is_none_or(|n| n <= MAX_REQS)
    }

    /// `used / capacity`, 0..=1, when both are known and the capacity is
    /// not zero.
    #[must_use]
    pub fn ratio(&self) -> Option<f64> {
        let (used, capacity) = (self.used?, self.capacity?);
        (capacity > 0).then(|| used.min(capacity) as f64 / capacity as f64)
    }
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_false(value: &bool) -> bool {
    !*value
}

/// A model's counters since the watcher started (#71), each at most
/// [`MAX_COUNTER`]. They only go back to zero when the watcher restarts:
/// an engine restart or an unload and reload carries on from the total.
/// Seconds are whole milliseconds.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CountersWire {
    /// Tokens generated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gen_tokens: Option<u64>,
    /// Milliseconds of prompt processing (prefill).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_ms: Option<u64>,
    /// Milliseconds of generation (decode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_ms: Option<u64>,
    /// Finished requests answered 2xx, from llama-swap's activity rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub req_ok: Option<u64>,
    /// Finished requests answered otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub req_err: Option<u64>,
    /// Time to first token, summed, and the requests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft: Option<SumCountWire>,
    /// Inter-token latency, summed, and the tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub itl: Option<SumCountWire>,
    /// Request duration, summed, and the requests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub e2e: Option<SumCountWire>,
}

impl CountersWire {
    /// True when every number is at most [`MAX_COUNTER`].
    #[must_use]
    pub fn is_valid(&self) -> bool {
        let pairs = [self.ttft, self.itl, self.e2e]
            .into_iter()
            .flatten()
            .flat_map(|pair| [pair.ms, pair.n]);
        [
            self.gen_tokens,
            self.prefill_ms,
            self.decode_ms,
            self.req_ok,
            self.req_err,
        ]
        .into_iter()
        .flatten()
        .chain(pairs)
        .all(|n| n <= MAX_COUNTER)
    }
}

/// A latency's milliseconds summed over `n` observations (#71): a
/// histogram's `_sum` and `_count`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SumCountWire {
    /// Milliseconds, summed.
    pub ms: u64,
    /// Observations.
    pub n: u64,
}

/// A server's own engine numbers (#31). Every field is optional. The
/// acceptance covers the latest metrics poll window with drafts; counters
/// count since the watcher started.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EngineWire {
    /// Speculative acceptance, accepted / draft tokens, 0..=1.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub spec_accept: Option<f32>,
    /// Speculative draft rounds since the watcher started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_drafts: Option<u64>,
    /// Tokens drafted since the watcher started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_draft_tokens: Option<u64>,
    /// Of [`Self::spec_draft_tokens`], those accepted. Never above it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_accepted_tokens: Option<u64>,
    /// Preemptions since the watcher started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preemptions: Option<u64>,
    /// The engine is asleep.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sleeping: Option<bool>,
    /// Expert cache hit rate of the newest finished request, 0..=1 (#54,
    /// Strata). Omitted by an older watcher and by other engines.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub expert_hit: Option<f32>,
    /// Share of that request's expert reads served over PCIe, 0..=1 (#54).
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub pcie_share: Option<f32>,
}

impl EngineWire {
    /// True when the numbers are in range: ratios in 0..=1 and accepted
    /// tokens not above draft tokens.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        [self.spec_accept, self.expert_hit, self.pcie_share]
            .into_iter()
            .all(|ratio| ratio.is_none_or(|v| v.is_finite() && (0.0..=1.0).contains(&v)))
            && self
                .spec_accepted_tokens
                .is_none_or(|accepted| self.spec_draft_tokens.is_some_and(|all| accepted <= all))
    }
}

/// One llama.cpp slot's context (#10). Numbers only.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlotCtxWire {
    /// Slot id, below [`MAX_SLOTS`], unique within its model.
    pub slot: u16,
    /// Context tokens the slot holds: prompt plus decoded. An idle slot
    /// keeps its last busy value, as its KV cache does. At most
    /// [`MAX_CTX_TOKENS`].
    pub used: u64,
    /// Context drops seen since the watcher started (the SLOTS sparkline's
    /// reset rule), by the watcher's best-guess reason (#9). Counters: they
    /// restart with the watcher.
    #[serde(default)]
    pub resets: SlotResetsWire,
}

/// A slot's context drops by reason (#9). Every reason is a guess from
/// token counts; `llama_watch::resets` states the rules. A zero is omitted.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct SlotResetsWire {
    /// Same conversation, shorter prompt, mostly cached.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub compacted: u64,
    /// A different conversation took the slot.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub new: u64,
    /// A conversation came back with its cache gone.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub evicted: u64,
    /// Not enough evidence.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub unknown: u64,
}

impl SlotResetsWire {
    /// Every count with its label word, in export order.
    #[must_use]
    pub fn entries(&self) -> [(&'static str, u64); 4] {
        [
            ("compacted", self.compacted),
            ("new", self.new),
            ("evicted", self.evicted),
            ("unknown", self.unknown),
        ]
    }
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_zero(value: &u64) -> bool {
    *value == 0
}

/// Upstream model lifecycle.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelState {
    /// Serving.
    Ready,
    /// Load in progress.
    Starting,
    /// Unload in progress.
    Stopping,
    /// Any other upstream word.
    Other,
}

/// Box token counters since watcher start.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Tokens {
    /// `None` when the counter was not measured. No numeric range.
    pub decoded_total: Option<u64>,
    /// Prompt tokens processed, like `decoded_total` (#11). Omitted when
    /// not measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_total: Option<u64>,
}

/// One configured fan (#11). Read-only numbers from the watcher's hwmon.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FanWire {
    /// Channel `N`, 1..=[`MAX_FAN_CHANNEL`], unique in the snapshot.
    pub channel: u8,
    /// The `[fans] labels` entry, or `fanN`: 1..=[`MAX_FAN_LABEL_CHARS`]
    /// printable ASCII characters.
    pub label: String,
    /// `fanN_input`, rpm, at most [`MAX_FAN_RPM`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rpm: Option<u32>,
    /// `pwmN` as 0..=1.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub pwm: Option<f32>,
}

/// One fan from any hwmon chip (#74), with compact keys.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FanRowWire {
    /// Stable chip name, as [`TempWire::chip`].
    #[serde(rename = "c")]
    pub chip: String,
    /// Channel `N` of `fanN_input`, 1..=[`MAX_FAN_CHANNEL`].
    #[serde(rename = "n")]
    pub channel: u8,
    /// Display label: 1..=[`MAX_FAN_LABEL_CHARS`] printable ASCII.
    #[serde(rename = "l")]
    pub label: String,
    /// `fanN_input`, rpm, at most [`MAX_FAN_RPM`].
    #[serde(rename = "r", default, skip_serializing_if = "Option::is_none")]
    pub rpm: Option<u32>,
    /// `pwmN`, 0..=255.
    #[serde(rename = "p", default, skip_serializing_if = "Option::is_none")]
    pub pwm: Option<u8>,
}

/// One temperature (#74), with compact keys: a full list is 32 rows.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TempWire {
    /// Stable chip name: the hwmon `name`, lowercased to `[a-z0-9_.-]`,
    /// with a device suffix when two chips share it (`nvme-345a`); `gpu`
    /// for the GPU.
    #[serde(rename = "c")]
    pub chip: String,
    /// The `tempN_label`, or `tempN` without one; printable ASCII.
    #[serde(rename = "s")]
    pub sensor: String,
    /// Tenths of a degree Celsius, within [`TEMP_TENTHS`].
    #[serde(rename = "t")]
    pub tenths: i16,
}

/// A chip name the wire accepts: 1..=[`MAX_TEMP_CHIP_CHARS`] of `[a-z0-9_.-]`.
#[must_use]
pub fn is_temp_chip(chip: &str) -> bool {
    !chip.is_empty()
        && chip.len() <= MAX_TEMP_CHIP_CHARS
        && chip.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'.' | b'-')
        })
}

/// A sensor name the wire accepts: 1..=[`MAX_TEMP_SENSOR_CHARS`] printable
/// ASCII, not blank.
#[must_use]
pub fn is_temp_sensor(sensor: &str) -> bool {
    !sensor.trim().is_empty()
        && sensor.len() <= MAX_TEMP_SENSOR_CHARS
        && sensor.bytes().all(|b| (0x20..=0x7e).contains(&b))
}

/// One source on the tty health line (#11).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SourceWire {
    /// `true` when the source answered (tty OK or idle), `false` when down.
    pub up: bool,
    /// Last poll duration, seconds, 0..=[`MAX_LATENCY_S`]. Omitted when the
    /// tty shows none.
    #[serde(default, with = "finite_f32", skip_serializing_if = "Option::is_none")]
    pub latency_s: Option<f32>,
}

/// Source health by fixed name. A source the watcher did not poll this tick
/// (llama-swap off or down, or still starting) is absent. A fixed set of
/// named fields, so a source added later is an unknown field to an older
/// reader, not an error.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Sources {
    /// llama-swap reachability and its `/running` latency.
    #[serde(
        rename = "llama-swap",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub llama_swap: Option<SourceWire>,
    /// `/running`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub running: Option<SourceWire>,
    /// `/upstream/<model>/slots`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slots: Option<SourceWire>,
    /// `/upstream/<model>/metrics`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<SourceWire>,
    /// `/api/metrics/activity`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activity: Option<SourceWire>,
    /// The GPU (NVML; `nvml` on the tty health line). Named `gpu` here and
    /// in the export, as the S11 and S16 fences keep that word out of the
    /// core and the exporter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<SourceWire>,
    /// hwmon (coolant, CPU temperature).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hwmon: Option<SourceWire>,
    /// `/proc` (CPU, memory).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proc: Option<SourceWire>,
}

impl Sources {
    /// Every source, by its wire and label name, in health-line order.
    #[must_use]
    pub fn entries(&self) -> [(&'static str, Option<SourceWire>); 8] {
        [
            ("llama-swap", self.llama_swap),
            ("running", self.running),
            ("slots", self.slots),
            ("metrics", self.metrics),
            ("activity", self.activity),
            ("gpu", self.gpu),
            ("hwmon", self.hwmon),
            ("proc", self.proc),
        ]
    }
}

/// Serialise `snapshot` as compact JSON.
///
/// A non-finite host number is written as JSON null. [`parse_validated`]
/// reads that null back as `None`. A failure is [`WireError::Encode`], never
/// an empty buffer.
pub fn to_json(snapshot: &WireSnapshot) -> Result<Vec<u8>, WireError> {
    serde_json::to_vec(snapshot).map_err(|_| WireError::Encode)
}

/// Parse a snapshot. The length is checked before any parse.
///
/// Does not apply [`validate`]. Crate-private so the writer cannot skip
/// [`parse_validated`].
pub(crate) fn from_bytes(bytes: &[u8]) -> Result<WireSnapshot, WireError> {
    if bytes.len() > MAX_BYTES {
        return Err(WireError::TooLong { len: bytes.len() });
    }
    serde_json::from_slice(bytes).map_err(|_| WireError::Parse)
}

/// The only function the writer may use to accept snapshot bytes.
///
/// Size cap, then parse, then [`validate`].
pub fn parse_validated(bytes: &[u8]) -> Result<SnapshotV1, WireError> {
    let snapshot = from_bytes(bytes)?;
    validate(&snapshot)?;
    Ok(snapshot)
}

/// Range, count, and canonical-name rules. Run this after [`from_bytes`].
pub fn validate(snapshot: &WireSnapshot) -> Result<(), WireError> {
    if snapshot.schema != SCHEMA {
        return Err(WireError::Schema);
    }
    check_pct("load_pct", snapshot.host.load_pct)?;
    check_range(
        "activity_pct",
        snapshot.host.activity_pct,
        0.0,
        ACTIVITY_MAX_PCT,
    )?;
    check_pct("cpu_pct", snapshot.host.cpu_pct)?;
    check_pct("cpu_topk_pct", snapshot.host.cpu_topk_pct)?;
    check_pct("gpu_pct", snapshot.host.gpu_pct)?;
    check_pct("mem_pct", snapshot.host.mem_pct)?;
    check_temp("coolant_c", snapshot.host.coolant_c)?;
    check_temp("cpu_c", snapshot.host.cpu_c)?;
    check_temp("gpu_c", snapshot.host.gpu_c)?;
    check_range("gpu_w", snapshot.host.gpu_w, 0.0, MAX_WATTS)?;
    check_range("gpu_limit_w", snapshot.host.gpu_limit_w, 0.0, MAX_WATTS)?;
    check_range("cpu_w", snapshot.host.cpu_w, 0.0, MAX_WATTS)?;
    check_range("disk_read_bps", snapshot.host.disk_read_bps, 0.0, MAX_BPS)?;
    check_range("disk_write_bps", snapshot.host.disk_write_bps, 0.0, MAX_BPS)?;
    check_range("net_rx_bps", snapshot.host.net_rx_bps, 0.0, MAX_BPS)?;
    check_range("net_tx_bps", snapshot.host.net_tx_bps, 0.0, MAX_BPS)?;
    check_pct("io_psi_pct", snapshot.host.io_psi_pct)?;
    check_pct("mem_psi_pct", snapshot.host.mem_psi_pct)?;
    check_pct("cpu_psi_pct", snapshot.host.cpu_psi_pct)?;
    check_range(
        "thermal_pct",
        snapshot.host.thermal_pct,
        0.0,
        ACTIVITY_MAX_PCT,
    )?;
    if let Some(src) = &snapshot.host.thermal_source
        && !is_source_label(src)
    {
        return Err(WireError::OutOfRange {
            field: "thermal_source",
        });
    }
    check_temp("hottest_c", snapshot.host.hottest_c)?;
    check_pct("effort_pct", snapshot.host.effort_pct)?;
    if let Some(src) = &snapshot.host.effort_source
        && !is_source_label(src)
    {
        return Err(WireError::OutOfRange {
            field: "effort_source",
        });
    }
    if let Some(wh) = snapshot.host.energy_wh
        && (!wh.is_finite() || !(0.0..=MAX_ENERGY_WH).contains(&wh))
    {
        return Err(WireError::OutOfRange { field: "energy_wh" });
    }
    for (field, bytes) in [
        ("vram_used_bytes", snapshot.host.vram_used_bytes),
        ("vram_total_bytes", snapshot.host.vram_total_bytes),
        ("mem_used_bytes", snapshot.host.mem_used_bytes),
        ("mem_total_bytes", snapshot.host.mem_total_bytes),
        ("swap_used_bytes", snapshot.host.swap_used_bytes),
        ("swap_total_bytes", snapshot.host.swap_total_bytes),
    ] {
        if bytes.is_some_and(|b| b > MAX_MEM_BYTES) {
            return Err(WireError::OutOfRange { field });
        }
    }
    validate_gpus(&snapshot.gpus)?;
    validate_fans(&snapshot.fans)?;
    validate_temps(&snapshot.temps)?;
    validate_fan_rows(&snapshot.fan_rows)?;
    validate_suspected_loads(&snapshot.suspected_loads)?;
    if let Some(sources) = &snapshot.sources {
        for (_, source) in sources.entries() {
            check_range(
                "latency_s",
                source.and_then(|s| s.latency_s),
                0.0,
                MAX_LATENCY_S,
            )?;
        }
    }
    if snapshot.ai.models.len() > MAX_MODELS {
        return Err(WireError::TooManyModels);
    }
    let slot_rows: usize = snapshot.ai.models.iter().map(|m| m.slot_ctx.len()).sum();
    if slot_rows > MAX_SLOT_CTX {
        return Err(WireError::Gauge);
    }
    if snapshot.ai.state != AiWire::Loaded && !snapshot.ai.models.is_empty() {
        return Err(WireError::ModelsNotLoaded);
    }
    for model in &snapshot.ai.models {
        validate_name(&model.name)?;
        if let Some(full) = &model.full_name {
            validate_full_name(full)?;
        }
        if let Some(id) = &model.id {
            validate_full_name(id)?;
        }
        if model
            .version
            .as_deref()
            .is_some_and(|v| !crate::detail::is_token(v))
        {
            return Err(WireError::Detail);
        }
        if let Some(detail) = &model.detail
            && !crate::detail::is_valid(detail)
        {
            return Err(WireError::Detail);
        }
        let not_ratio = |value: Option<f32>| {
            value.is_some_and(|ratio| !ratio.is_finite() || !(0.0..=1.0).contains(&ratio))
        };
        if model.running.is_some_and(|n| n > MAX_REQS)
            || model.queued.is_some_and(|n| n > MAX_REQS)
            || model.max_running.is_some_and(|n| n > MAX_REQS)
            || model.inflight.is_some_and(|n| n > MAX_REQS)
            || not_ratio(model.kv_fill)
            || model.slots_total.is_some_and(|n| n > MAX_SLOTS)
            || model
                .counters
                .as_ref()
                .is_some_and(|counters| !counters.is_valid())
            || model.kv.is_some_and(|kv| !kv.is_valid())
            || model
                .prompt_cached_tokens
                .is_some_and(|cached| model.prompt_tokens.is_none_or(|all| cached > all))
        {
            return Err(WireError::Gauge);
        }
        if model
            .engine
            .as_ref()
            .is_some_and(|engine| !engine.is_valid())
        {
            return Err(WireError::Gauge);
        }
        validate_slot_ctx(&model.slot_ctx)?;
    }
    Ok(())
}

fn validate_suspected_loads(rows: &[SuspectedLoadWire]) -> Result<(), WireError> {
    if rows.len() > MAX_SUSPECTED_LOADS {
        return Err(WireError::Gauge);
    }
    for (i, row) in rows.iter().enumerate() {
        validate_full_name(&row.model)?;
        if row.count == 0 || rows[..i].iter().any(|other| other.model == row.model) {
            return Err(WireError::Gauge);
        }
    }
    Ok(())
}

fn validate_slot_ctx(rows: &[SlotCtxWire]) -> Result<(), WireError> {
    for (i, row) in rows.iter().enumerate() {
        if row.slot >= MAX_SLOTS
            || row.used > MAX_CTX_TOKENS
            || rows[..i].iter().any(|other| other.slot == row.slot)
        {
            return Err(WireError::Gauge);
        }
    }
    Ok(())
}

fn validate_fans(fans: &[FanWire]) -> Result<(), WireError> {
    if fans.len() > MAX_FANS {
        return Err(WireError::Fan);
    }
    for (i, fan) in fans.iter().enumerate() {
        if !(1..=MAX_FAN_CHANNEL).contains(&fan.channel)
            || fans[..i].iter().any(|other| other.channel == fan.channel)
            || fan.label.is_empty()
            || fan.label.chars().count() > MAX_FAN_LABEL_CHARS
            || !fan
                .label
                .chars()
                .all(|c| ('\u{20}'..='\u{7e}').contains(&c))
            || fan.rpm.is_some_and(|rpm| rpm > MAX_FAN_RPM)
            || fan
                .pwm
                .is_some_and(|pwm| !pwm.is_finite() || !(0.0..=1.0).contains(&pwm))
        {
            return Err(WireError::Fan);
        }
    }
    Ok(())
}

fn validate_gpus(rows: &[GpuWire]) -> Result<(), WireError> {
    if rows.len() > MAX_GPUS {
        return Err(WireError::OutOfRange { field: "gpus" });
    }
    for (i, gpu) in rows.iter().enumerate() {
        let valid_label = |s: &str| {
            !s.is_empty()
                && s.chars().count() <= MAX_GPU_LABEL_CHARS
                && !s.chars().any(char::is_control)
        };
        if gpu.index > 255
            || (gpu.uuid.is_empty() && gpu.pci.is_empty())
            || (!gpu.uuid.is_empty() && !valid_label(&gpu.uuid))
            || !valid_label(&gpu.name)
            || (!gpu.pci.is_empty() && !valid_label(&gpu.pci))
            || (!gpu.label.is_empty() && !valid_label(&gpu.label))
            || rows[..i].iter().any(|g| {
                g.index == gpu.index
                    || (!gpu.uuid.is_empty() && g.uuid.eq_ignore_ascii_case(&gpu.uuid))
                    || (!gpu.pci.is_empty() && g.pci.eq_ignore_ascii_case(&gpu.pci))
            })
        {
            return Err(WireError::OutOfRange { field: "gpus" });
        }
        check_pct("gpu_pct", gpu.gpu_pct)?;
        check_pct("mem_util_pct", gpu.mem_util_pct)?;
        check_temp("gpu_c", gpu.gpu_c)?;
        check_temp("mem_temp_c", gpu.mem_temp_c)?;
        check_range("gpu_w", gpu.gpu_w, 0.0, MAX_WATTS)?;
        check_range("gpu_limit_w", gpu.gpu_limit_w, 0.0, MAX_WATTS)?;
        if gpu.vram_used_bytes.is_some_and(|v| v > MAX_MEM_BYTES)
            || gpu.vram_total_bytes.is_some_and(|v| v > MAX_MEM_BYTES)
            || gpu.sm_mhz.is_some_and(|m| m > MAX_SM_MHZ)
            || gpu.mem_mhz.is_some_and(|m| m > MAX_MEM_MHZ)
            || gpu.fan_pct.is_some_and(|f| f > 100)
        {
            return Err(WireError::OutOfRange { field: "gpus" });
        }
    }
    Ok(())
}

fn validate_fan_rows(rows: &[FanRowWire]) -> Result<(), WireError> {
    if rows.len() > MAX_FAN_ROWS {
        return Err(WireError::FanRow);
    }
    for (i, row) in rows.iter().enumerate() {
        if !is_temp_chip(&row.chip)
            || !(1..=MAX_FAN_CHANNEL).contains(&row.channel)
            || rows[..i]
                .iter()
                .any(|other| other.chip == row.chip && other.channel == row.channel)
            || row.label.trim().is_empty()
            || row.label.chars().count() > MAX_FAN_LABEL_CHARS
            || !row
                .label
                .chars()
                .all(|c| ('\u{20}'..='\u{7e}').contains(&c))
            || row.rpm.is_some_and(|rpm| rpm > MAX_FAN_RPM)
        {
            return Err(WireError::FanRow);
        }
    }
    Ok(())
}

fn validate_temps(temps: &[TempWire]) -> Result<(), WireError> {
    if temps.len() > MAX_TEMPS {
        return Err(WireError::Temp);
    }
    for (i, row) in temps.iter().enumerate() {
        if !is_temp_chip(&row.chip)
            || !is_temp_sensor(&row.sensor)
            || !TEMP_TENTHS.contains(&row.tenths)
            || temps[..i]
                .iter()
                .any(|other| other.chip == row.chip && other.sensor == row.sensor)
        {
            return Err(WireError::Temp);
        }
    }
    Ok(())
}

fn is_source_label(label: &str) -> bool {
    !label.trim().is_empty()
        && label.len() <= MAX_SOURCE_LABEL_CHARS
        && label.bytes().all(|b| (0x20..=0x7e).contains(&b))
}

fn check_pct(field: &'static str, value: Option<f32>) -> Result<(), WireError> {
    check_range(field, value, 0.0, 100.0)
}

fn check_temp(field: &'static str, value: Option<f32>) -> Result<(), WireError> {
    check_range(field, value, -20.0, 150.0)
}

fn check_range(
    field: &'static str,
    value: Option<f32>,
    low: f32,
    high: f32,
) -> Result<(), WireError> {
    if let Some(value) = value
        && (!value.is_finite() || !(low..=high).contains(&value))
    {
        return Err(WireError::OutOfRange { field });
    }
    Ok(())
}

fn validate_name(name: &str) -> Result<(), WireError> {
    if name.is_empty()
        || name.chars().count() > MAX_NAME_CHARS
        || !name.chars().all(is_name_char)
        || name != crate::names::sanitize_wire(name)
    {
        return Err(WireError::Name);
    }
    Ok(())
}

fn validate_full_name(name: &str) -> Result<(), WireError> {
    if name.is_empty()
        || name.chars().count() > MAX_FULL_NAME_CHARS
        || !name.chars().all(is_name_char)
        || name != crate::names::sanitize(name, MAX_FULL_NAME_CHARS)
    {
        return Err(WireError::Detail);
    }
    Ok(())
}

fn is_name_char(c: char) -> bool {
    ('\u{20}'..='\u{7e}').contains(&c) || c == '…'
}

/// `Option<f32>` that writes non-finite numbers as null.
mod finite_f32 {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S>(value: &Option<f32>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match *value {
            Some(number) if number.is_finite() => serializer.serialize_some(&number),
            _ => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Option<f32>, D::Error>
    where
        D: Deserializer<'de>,
    {
        Option::<f32>::deserialize(deserializer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn down() -> WireSnapshot {
        WireSnapshot {
            gpus: Vec::new(),
            schema: SCHEMA,
            run_id: 1,
            seq: 1,
            t_mono_ns: 1,
            t_wall_ms: 1,
            host: Host {
                load_pct: None,
                activity_pct: None,
                cpu_pct: None,
                cpu_topk_pct: None,
                gpu_pct: None,
                mem_pct: None,
                coolant_c: None,
                cpu_c: None,
                gpu_c: None,
                gpu_w: None,
                gpu_limit_w: None,
                cpu_w: None,
                vram_used_bytes: None,
                vram_total_bytes: None,
                mem_used_bytes: None,
                mem_total_bytes: None,
                disk_read_bps: None,
                disk_write_bps: None,
                net_rx_bps: None,
                net_tx_bps: None,
                io_psi_pct: None,
                mem_psi_pct: None,
                cpu_psi_pct: None,
                swap_used_bytes: None,
                swap_total_bytes: None,
                ..Default::default()
            },
            ai: Ai {
                state: AiWire::Down,
                models: Vec::new(),
            },
            tokens: Tokens {
                decoded_total: None,
                prompt_total: None,
            },
            fans: Vec::new(),
            fan_rows: Vec::new(),
            temps: Vec::new(),
            sources: None,
            suspected_loads: Vec::new(),
        }
    }

    #[test]
    fn from_bytes_is_unvalidated() {
        let mut snap = down();
        snap.schema = 2;
        let bytes = to_json(&snap).expect("encode");
        let parsed = from_bytes(&bytes).expect("schema 2 still parses");
        assert_eq!(parsed.schema, 2);
        assert_eq!(parse_validated(&bytes), Err(WireError::Schema));
    }
}
