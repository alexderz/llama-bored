//! Content-free dashboard telemetry wire contract (`/run/llama-watch/dash.json`).
//!
//! `llama-watch` writes this file atomically alongside `snapshot.json` for
//! `llama-screen` (the pure-CPU 1080p pixel renderer). It carries structured
//! numbers, model/engine identifiers, slot/cadence states, timeline buckets,
//! and recent request counts/yields — never prompt or response text.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Schema version of [`DashState`].
pub const DASH_SCHEMA: u8 = 1;
/// Published path for the dashboard telemetry file.
pub const DASH_PATH: &str = "/run/llama-watch/dash.json";
/// Maximum accepted size of `dash.json` before parsing (256 KiB).
pub const DASH_MAX_BYTES: usize = 256 * 1024;
/// Maximum model lanes carried.
pub const MAX_LANES: usize = 8;
/// Maximum per-model slot rows carried.
pub const MAX_LANE_SLOTS: usize = 16;
/// Maximum token-cadence samples per lane.
pub const MAX_CADENCE_SAMPLES: usize = 48;
/// Maximum 2-second timeline points (6 minutes).
pub const MAX_TIMELINE_POINTS: usize = 180;
/// Maximum recent request rows carried.
pub const MAX_RECENT_ROWS: usize = 20;

/// Why a `dash.json` buffer was rejected.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum DashError {
    #[error("dashboard telemetry length {len} exceeds maximum")]
    TooLong { len: usize },
    #[error("dashboard telemetry is not valid JSON")]
    Parse,
    #[error("dashboard telemetry schema is not 1")]
    Schema,
    #[error("dashboard telemetry failed bounds validation")]
    Invalid,
    #[error("dashboard telemetry could not be encoded")]
    Encode,
}

/// Complete content-free state for one dashboard frame.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DashState {
    pub schema: u8,
    pub run_id: u64,
    pub seq: u64,
    pub t_mono_ns: u64,
    pub t_wall_ms: u64,
    pub uptime_s: u64,
    #[serde(default)]
    pub host_name: String,
    /// Host local clock string (for example `"2026-12-06 18:11:30"`).
    #[serde(default)]
    pub clock: String,
    /// Machine status label: `crunching`, `streaming`, `ready`, `idle`, `starting`, `ai_down`, `no_llama`.
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub speed: DashSpeed,
    #[serde(default)]
    pub yield_stats: DashYield,
    #[serde(default)]
    pub lanes: Vec<DashLane>,
    /// Newest first, 2 seconds per bucket.
    #[serde(default)]
    pub timeline: Vec<DashTimelinePoint>,
    /// Newest first, content-free request ledger.
    #[serde(default)]
    pub recent: Vec<DashRecentRow>,
    #[serde(default)]
    pub health_errors: u64,
}

/// Speed pillar telemetry.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DashSpeed {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write_tps: Option<f32>,
    #[serde(default)]
    pub write_src: String,
    #[serde(default)]
    pub write_ceiling: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_tps: Option<f32>,
    #[serde(default)]
    pub read_src: String,
    #[serde(default)]
    pub read_ceiling: f32,
    #[serde(default)]
    pub running: u32,
    #[serde(default)]
    pub queued: u32,
    #[serde(default)]
    pub prefilling: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub itl_p50_ms: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub itl_max_ms: Option<f32>,
    #[serde(default)]
    pub spec_summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ctx_scanned_tps: Option<f32>,
}

/// Outcome-per-effort (Yield) pillar telemetry.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DashYield {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_tok_per_j: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub all_tok_per_j: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wh_per_m_out: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_hit_pct: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_reuse_x: Option<f32>,
    #[serde(default)]
    pub roofline: String,
    #[serde(default)]
    pub session_out_tokens: u64,
    #[serde(default)]
    pub session_prompt_tokens: u64,
    #[serde(default)]
    pub session_cached_tokens: u64,
    #[serde(default)]
    pub session_energy_wh: f64,
    #[serde(default)]
    pub session_req_ok: u64,
    #[serde(default)]
    pub session_req_err: u64,
}

/// One loaded model's kinetic activity lane (no prompt/response text).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DashLane {
    pub id: String,
    pub name: String,
    pub engine: String,
    pub active: bool,
    #[serde(default)]
    pub gpu_tag: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_gb: Option<f32>,
    #[serde(default)]
    pub specs: String,
    #[serde(default)]
    pub running: u32,
    #[serde(default)]
    pub queued: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_pct: Option<f32>,
    #[serde(default)]
    pub rate_text: String,
    /// Per-slot rows when the engine exposes `/slots`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slots: Vec<DashSlot>,
    /// 0..=100 quantized token-cadence pulse heights (newest last) for engines without `/slots`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cadence: Vec<u8>,
}

/// One active or idle slot inside a [`DashLane`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DashSlot {
    pub id: String,
    /// `DECODE`, `PREFILL`, or `IDLE`.
    pub phase: String,
    /// 0..=100 percentage widths of the context bar.
    pub cached_pct: u8,
    pub new_pct: u8,
    pub out_pct: u8,
    pub ctx_text: String,
    pub rate_text: String,
    pub beats: u32,
}

/// One 2-second bucket on the synchronized dual-track timeline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DashTimelinePoint {
    pub write_tps: f32,
    pub read_tps: f32,
    pub thermal_pct: f32,
    pub yield_tok_j: f32,
}

/// One content-free request row in the recent activity and yield ledger.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DashRecentRow {
    pub id: u32,
    pub time: String,
    pub model: String,
    pub live: bool,
    pub state: String,
    pub prompt_tok: u64,
    pub cached_tok: u64,
    #[serde(default)]
    pub cached_unknown: bool,
    pub new_tok: u64,
    pub output_tok: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write_tps: Option<f32>,
    #[serde(default)]
    pub write_approx: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yield_tok_j: Option<f32>,
    pub dur: String,
    #[serde(default)]
    pub err: bool,
}

/// Encode [`DashState`] as compact JSON.
pub fn to_json(state: &DashState) -> Result<Vec<u8>, DashError> {
    serde_json::to_vec(state).map_err(|_| DashError::Encode)
}

/// Parse and validate a `dash.json` byte slice.
pub fn parse_validated(bytes: &[u8]) -> Result<DashState, DashError> {
    if bytes.len() > DASH_MAX_BYTES {
        return Err(DashError::TooLong { len: bytes.len() });
    }
    let state: DashState = serde_json::from_slice(bytes).map_err(|_| DashError::Parse)?;
    validate(&state)?;
    Ok(state)
}

/// Bounds and printable-string validation.
pub fn validate(state: &DashState) -> Result<(), DashError> {
    if state.schema != DASH_SCHEMA {
        return Err(DashError::Schema);
    }
    if state.lanes.len() > MAX_LANES
        || state.timeline.len() > MAX_TIMELINE_POINTS
        || state.recent.len() > MAX_RECENT_ROWS
    {
        return Err(DashError::Invalid);
    }
    if !safe_text(&state.host_name, 64)
        || !safe_text(&state.clock, 32)
        || !safe_text(&state.state, 32)
        || !safe_text(&state.speed.write_src, 48)
        || !safe_text(&state.speed.read_src, 48)
        || !safe_text(&state.speed.spec_summary, 96)
        || !safe_text(&state.yield_stats.roofline, 128)
    {
        return Err(DashError::Invalid);
    }
    for lane in &state.lanes {
        if lane.slots.len() > MAX_LANE_SLOTS
            || lane.cadence.len() > MAX_CADENCE_SAMPLES
            || !safe_text(&lane.id, 96)
            || !safe_text(&lane.name, 96)
            || !safe_text(&lane.engine, 32)
            || !safe_text(&lane.gpu_tag, 32)
            || !safe_text(&lane.specs, 128)
            || !safe_text(&lane.rate_text, 64)
        {
            return Err(DashError::Invalid);
        }
        for slot in &lane.slots {
            if !safe_text(&slot.id, 16)
                || !safe_text(&slot.phase, 16)
                || !safe_text(&slot.ctx_text, 32)
                || !safe_text(&slot.rate_text, 32)
            {
                return Err(DashError::Invalid);
            }
        }
    }
    for row in &state.recent {
        if !safe_text(&row.time, 32)
            || !safe_text(&row.model, 96)
            || !safe_text(&row.state, 24)
            || !safe_text(&row.dur, 24)
        {
            return Err(DashError::Invalid);
        }
    }
    Ok(())
}

fn safe_text(s: &str, max_chars: usize) -> bool {
    s.chars().count() <= max_chars && !s.chars().any(char::is_control)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_bounds_check() {
        let state = DashState {
            schema: DASH_SCHEMA,
            run_id: 42,
            seq: 7,
            host_name: "NODE".into(),
            state: "crunching".into(),
            ..DashState::default()
        };
        let bytes = to_json(&state).expect("encode");
        let parsed = parse_validated(&bytes).expect("parse");
        assert_eq!(parsed, state);

        let mut bad = state;
        bad.schema = 99;
        let bad_bytes = to_json(&bad).expect("encode");
        assert_eq!(parse_validated(&bad_bytes), Err(DashError::Schema));
    }

    #[test]
    fn rejects_control_chars_and_oversize() {
        let bad = DashState {
            schema: DASH_SCHEMA,
            host_name: "bad\x1b[31m".into(),
            ..DashState::default()
        };
        let bytes = to_json(&bad).expect("encode");
        assert_eq!(parse_validated(&bytes), Err(DashError::Invalid));

        let big = vec![b' '; DASH_MAX_BYTES + 1];
        assert!(matches!(
            parse_validated(&big),
            Err(DashError::TooLong { .. })
        ));
    }
}
