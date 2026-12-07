//! Assemble content-free [`DashState`] for `llama-screen` (`/run/llama-watch/dash.json`).
//!
//! Computes effective throughput fallbacks (for engines without split prefill/decode
//! timings), live and session energy yield (`tok/J`, `Wh / 1M out`), prefix cache
//! leverage, per-model kinetic activity lanes (slots or token-cadence waveform),
//! synchronized 6-minute dual-track timeline points, and recent yield rows.
//! Carries zero prompt or response text.

use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use llama_core::dash::{
    DASH_SCHEMA, DashLane, DashRecentRow, DashSlot, DashSpeed, DashState, DashTimelinePoint,
    DashYield, MAX_CADENCE_SAMPLES, MAX_LANE_SLOTS, MAX_LANES, MAX_RECENT_ROWS,
    MAX_TIMELINE_POINTS,
};
use llama_core::names::sanitize;
use llama_core::sample::LlamaView;

use crate::collector::WatchSample;
use crate::poller::LlamaDetail;
use crate::thermal::roofline_summary;
use crate::tty::layout::{TtyModel, WatchState};

/// Persistent rolling history kept inside `llama-watch` to populate `dash.json`.
#[derive(Debug)]
pub struct DashHistory {
    /// 2-second bucketed `(thermal_pct, yield_tok_j)` ring, newest first.
    buckets: VecDeque<(f32, f32)>,
    last_bucket_at: Option<Instant>,
    bucket_thermal_sum: f32,
    bucket_yield_sum: f32,
    bucket_samples: u32,
    /// Per-model 32-tick cadence pulse ring (0..=100), newest last.
    cadence: BTreeMap<String, VecDeque<u8>>,
    /// Last published `dash.json` time (throttled to ~4 Hz).
    last_publish_at: Option<Instant>,
    /// Previous decoded token counter per model id for cadence pulse deltas.
    last_gen_tokens: BTreeMap<String, u64>,
}

impl Default for DashHistory {
    fn default() -> Self {
        Self {
            buckets: VecDeque::with_capacity(MAX_TIMELINE_POINTS),
            last_bucket_at: None,
            bucket_thermal_sum: 0.0,
            bucket_yield_sum: 0.0,
            bucket_samples: 0,
            cadence: BTreeMap::new(),
            last_publish_at: None,
            last_gen_tokens: BTreeMap::new(),
        }
    }
}

impl DashHistory {
    /// True when at least 250 ms elapsed since the last `dash.json` write.
    #[must_use]
    pub fn should_publish(&self, mono: Instant) -> bool {
        self.last_publish_at
            .is_none_or(|at| mono.saturating_duration_since(at) >= Duration::from_millis(250))
    }

    pub fn mark_published(&mut self, mono: Instant) {
        self.last_publish_at = Some(mono);
    }

    fn record_timeline(&mut self, mono: Instant, thermal_pct: f32, yield_tok_j: f32) {
        self.bucket_thermal_sum += thermal_pct;
        self.bucket_yield_sum += yield_tok_j;
        self.bucket_samples = self.bucket_samples.saturating_add(1);
        let due = self
            .last_bucket_at
            .is_none_or(|at| mono.saturating_duration_since(at) >= Duration::from_secs(2));
        if due {
            let n = self.bucket_samples.max(1) as f32;
            let t = self.bucket_thermal_sum / n;
            let y = self.bucket_yield_sum / n;
            self.buckets.push_front((t, y));
            while self.buckets.len() > MAX_TIMELINE_POINTS {
                self.buckets.pop_back();
            }
            self.last_bucket_at = Some(mono);
            self.bucket_thermal_sum = 0.0;
            self.bucket_yield_sum = 0.0;
            self.bucket_samples = 0;
        }
    }

    fn push_cadence(&mut self, key: &str, level: u8) -> Vec<u8> {
        let ring = self
            .cadence
            .entry(key.to_owned())
            .or_insert_with(|| VecDeque::from(vec![0u8; 32]));
        ring.push_back(level.min(100));
        while ring.len() > 32.min(MAX_CADENCE_SAMPLES) {
            ring.pop_front();
        }
        ring.iter().copied().collect()
    }
}

/// Build one content-free [`DashState`] from the current tick.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn build(
    sample: &WatchSample,
    llama: &LlamaView,
    detail: &LlamaDetail,
    model: &TtyModel,
    history: &mut DashHistory,
    mono: Instant,
    wall: SystemTime,
    started: Instant,
) -> DashState {
    let uptime_s = mono.saturating_duration_since(started).as_secs();
    let wall_ms = wall
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));

    let gpu_w = sample.gpu.power_mw.map(|mw| f64::from(mw) / 1000.0);

    // Effective throughput fallback: if live gen_tps is absent or zero while recent
    // finished requests came in within the last few seconds from an OpenAI-compatible
    // backend lacking split timings, estimate output_tok / duration_s. `is_live`
    // distinguishes a rate the host is producing now from history (`last`, `~…`).
    let WriteRate {
        tps: write_tps,
        src: write_src,
        is_live: write_is_live,
    } = resolve_write_rate(model);
    let (read_tps, read_src) = resolve_read_rate(model);

    // Compute live energy yield (tok/J = tok/s / W).
    let active_w = gpu_w.filter(|w| *w >= 5.0);
    let out_tok_per_j = match (write_tps, active_w) {
        (Some(tps), Some(w)) if tps > 0.0 => Some((f64::from(tps) / w) as f32),
        _ => None,
    };
    let all_tok_per_j = match (write_tps, read_tps, active_w) {
        (w_tps, r_tps, Some(w)) => {
            let sum = f64::from(w_tps.unwrap_or(0.0)) + f64::from(r_tps.unwrap_or(0.0));
            (sum > 0.0).then_some((sum / w) as f32)
        }
        _ => None,
    };
    // Wh per 1M output tokens = (1e6 / tok_per_j) / 3600
    let wh_per_m_out = out_tok_per_j
        .filter(|v| *v > 0.001)
        .map(|tj| (1_000_000.0 / f64::from(tj) / 3600.0) as f32);

    // Session totals across all tracked model series.
    let mut session_out = 0u64;
    let mut session_prompt = 0u64;
    let mut session_cached = 0u64;
    let mut session_req_ok = 0u64;
    let mut session_req_err = 0u64;
    let mut ttft_s_sum = 0.0f64;
    let mut ttft_n = 0u64;
    let mut itl_s_sum = 0.0f64;
    let mut itl_n = 0u64;
    for s in &detail.series {
        session_out = session_out.saturating_add(s.generation_tokens.unwrap_or(0));
        session_req_ok = session_req_ok.saturating_add(s.requests_ok.unwrap_or(0));
        session_req_err = session_req_err.saturating_add(s.requests_error.unwrap_or(0));
        if let Some(t) = s.ttft {
            ttft_s_sum += t.sum;
            ttft_n = ttft_n.saturating_add(t.count.max(0.0) as u64);
        }
        if let Some(i) = s.itl {
            itl_s_sum += i.sum;
            itl_n = itl_n.saturating_add(i.count.max(0.0) as u64);
        }
    }
    for pc in &detail.prompt_cache {
        session_prompt = session_prompt.saturating_add(pc.prompt);
        session_cached = session_cached.saturating_add(pc.cached.unwrap_or(0));
    }
    if session_out == 0 {
        session_out = llama.decoded_total.unwrap_or(0);
    }
    if session_prompt == 0 {
        session_prompt = llama.prompt_total.unwrap_or(0);
    }

    // Recent cache hit rate (prefer last 8 requests if present, else session).
    let (cache_hit_pct, cache_reuse_x) =
        compute_cache_leverage(model, session_prompt, session_cached);

    let thermal_now = sample.thermal.thermal_pct.unwrap_or(0.0);
    history.record_timeline(mono, thermal_now, out_tok_per_j.unwrap_or(0.0));

    // Synchronized dual-track timeline (newest first, up to 180 points).
    let mut timeline = Vec::with_capacity(MAX_TIMELINE_POINTS);
    let chart_rev: Vec<_> = model.chart.iter().rev().take(MAX_TIMELINE_POINTS).collect();
    let len = chart_rev
        .len()
        .max(history.buckets.len())
        .min(MAX_TIMELINE_POINTS);
    for idx in 0..len {
        let cb = chart_rev.get(idx);
        let (t_pct, y_tj) = history
            .buckets
            .get(idx)
            .copied()
            .unwrap_or((thermal_now, out_tok_per_j.unwrap_or(0.0)));
        timeline.push(DashTimelinePoint {
            write_tps: cb.and_then(|b| b.gen_tps).unwrap_or(0.0) as f32,
            read_tps: cb.and_then(|b| b.prompt_tps).unwrap_or(0.0) as f32,
            thermal_pct: t_pct,
            yield_tok_j: y_tj,
        });
    }

    // Build per-model kinetic lanes (up to MAX_LANES).
    let lanes = build_lanes(sample, llama, detail, model, history, gpu_w);

    // Content-free recent request ledger (up to MAX_RECENT_ROWS).
    let recent = build_recent(model, gpu_w);

    // Spec summary from active engines.
    let spec_summary = build_spec_summary(llama);

    // Roofline bottleneck callout.
    let roofline = roofline_summary(
        &sample.gpu_devices,
        &sample.thermal,
        sample.snapshot.coolant_c,
        sample.host_io.io_psi,
    );

    let ttft_ms = (ttft_n > 0).then(|| ((ttft_s_sum / ttft_n as f64) * 1000.0) as f32);
    let itl_p50_ms = model
        .rate_lines
        .itl_p50
        .map(|s| (s * 1000.0) as f32)
        .or_else(|| (itl_n > 0).then(|| ((itl_s_sum / itl_n as f64) * 1000.0) as f32));
    let itl_max_ms = model.rate_lines.itl_max.map(|(s, _)| (s * 1000.0) as f32);

    let running = model
        .rate_lines
        .running
        .unwrap_or_else(|| lanes.iter().map(|l| l.running).sum::<u32>());
    let queued = model
        .rate_lines
        .queued
        .unwrap_or_else(|| lanes.iter().map(|l| l.queued).sum::<u32>());
    let prefilling = model.rate_lines.prefilling.unwrap_or(0);

    let state_word = resolve_state_word(&StateFacts {
        model_loading: model.model_loading,
        watch_state: model.state,
        running,
        prefilling,
        write_tps,
        write_is_live,
        effort_pct: sample.effort.effort_pct,
        active_lanes: lanes.iter().filter(|l| l.active).count(),
        has_models: !llama.models.is_empty(),
    });

    DashState {
        schema: DASH_SCHEMA,
        run_id: 0,
        seq: model.snapshot.unwrap_or(0),
        t_mono_ns: 0,
        t_wall_ms: wall_ms,
        uptime_s,
        host_name: sanitize(&model.host, 48),
        clock: sanitize(&model.clock, 32),
        state: state_word.into(),
        speed: DashSpeed {
            write_tps,
            write_src: sanitize(&write_src, 44),
            write_ceiling: model.gen_ceiling.max(10.0) as f32,
            read_tps,
            read_src: sanitize(&read_src, 44),
            read_ceiling: model.prompt_ceiling.max(100.0) as f32,
            running,
            queued,
            prefilling,
            ttft_ms,
            itl_p50_ms,
            itl_max_ms,
            spec_summary: sanitize(&spec_summary, 92),
            ctx_scanned_tps: estimate_ctx_scanned_tps(model),
        },
        yield_stats: DashYield {
            out_tok_per_j,
            all_tok_per_j,
            wh_per_m_out,
            cache_hit_pct,
            cache_reuse_x,
            roofline: sanitize(&roofline, 124),
            session_out_tokens: session_out,
            session_prompt_tokens: session_prompt,
            session_cached_tokens: session_cached,
            session_energy_wh: sample.energy_wh.unwrap_or(0.0),
            session_req_ok,
            session_req_err,
        },
        lanes,
        timeline,
        recent,
        health_errors: model.errors,
    }
}

/// Effective write rate with its provenance and whether it is live.
struct WriteRate {
    tps: Option<f32>,
    src: String,
    /// True only when this rate was measured while the host was generating.
    is_live: bool,
}

/// Facts the top-bar state word is decided from.
struct StateFacts {
    model_loading: bool,
    watch_state: WatchState,
    running: u32,
    prefilling: u32,
    write_tps: Option<f32>,
    write_is_live: bool,
    effort_pct: Option<f32>,
    active_lanes: usize,
    has_models: bool,
}

/// Resolve the top-bar state word. A rate carried over from a finished
/// request (`~tokens/dur`, `last`) is history, so an idle host with models
/// loaded reports `ready` rather than `crunching`.
fn resolve_state_word(f: &StateFacts) -> &'static str {
    if f.model_loading {
        return "starting";
    }
    if matches!(f.watch_state, WatchState::AiDown) {
        return "ai_down";
    }
    if matches!(f.watch_state, WatchState::NoLlama) {
        return "no_llama";
    }
    let crunching = matches!(f.watch_state, WatchState::Generating)
        || f.running > 0
        || f.prefilling > 0
        || (f.write_is_live && f.write_tps.is_some_and(|v| v > 1.0))
        || f.effort_pct.is_some_and(|e| e >= 50.0);
    if crunching {
        if f.active_lanes >= 2 {
            "full_house"
        } else {
            "crunching"
        }
    } else if f.has_models {
        "ready"
    } else {
        "idle"
    }
}

fn parse_dur_seconds(dur: &str) -> Option<f64> {
    let trimmed = dur.trim().trim_end_matches('~');
    if let Some(ms) = trimmed.strip_suffix("ms") {
        return ms.trim().parse::<f64>().ok().map(|v| v / 1000.0);
    }
    if let Some(s) = trimmed.strip_suffix('s') {
        if let Some((m_part, s_part)) = s.split_once('m') {
            let mins = m_part.trim().parse::<f64>().ok()?;
            let secs = s_part.trim().parse::<f64>().ok()?;
            return Some(mins * 60.0 + secs);
        }
        return s.trim().parse::<f64>().ok();
    }
    None
}

// Resolve the write rate with provenance. Only a rate measured during live
// generation (`gen_tps` or a live request) is marked `is_live`; a finished
// row's tokens/duration estimate and `gen_last` are history.
fn resolve_write_rate(model: &TtyModel) -> WriteRate {
    if let Some(rate) = model.gen_tps.filter(|v| v.is_finite() && *v > 0.0) {
        return WriteRate {
            tps: Some(rate as f32),
            src: "live".into(),
            is_live: true,
        };
    }
    // Check if the newest finished/live request has output tokens + duration (OpenAI fallback).
    if let Some(req) = model.requests.first() {
        if let Some(rate) = req.gen_tps.filter(|v| v.is_finite() && *v > 0.0) {
            return WriteRate {
                tps: Some(rate as f32),
                src: if req.live {
                    "live".into()
                } else {
                    "last".into()
                },
                is_live: req.live,
            };
        }
        if req.output_tok > 0
            && let Some(dur_s) = parse_dur_seconds(&req.dur).filter(|s| *s >= 0.05)
        {
            let eff = (req.output_tok as f64 / dur_s) as f32;
            let label = format!(
                "~{}/{}",
                compact_count(req.output_tok),
                req.dur.trim_end_matches('~')
            );
            return WriteRate {
                tps: Some(eff),
                src: label,
                // A finished row's estimate is history; only an in-flight
                // request (`req.live`) counts as live activity.
                is_live: req.live,
            };
        }
    }
    if let Some(last) = model.gen_last.filter(|v| v.is_finite() && *v > 0.0) {
        return WriteRate {
            tps: Some(last as f32),
            src: "last".into(),
            is_live: false,
        };
    }
    WriteRate {
        tps: None,
        src: "idle".into(),
        is_live: false,
    }
}

fn resolve_read_rate(model: &TtyModel) -> (Option<f32>, String) {
    if let Some(rate) = model.prompt_tps.filter(|v| v.is_finite() && *v > 0.0) {
        return (Some(rate as f32), "live".into());
    }
    if let Some(req) = model.requests.first() {
        if let Some(rate) = req.prompt_tps.filter(|v| v.is_finite() && *v > 0.0) {
            return (
                Some(rate as f32),
                if req.live {
                    "live".into()
                } else {
                    "last".into()
                },
            );
        }
        let new_tok = req.input_tok.saturating_sub(req.cached_tok);
        if new_tok > 0
            && let Some(dur_s) = parse_dur_seconds(&req.dur).filter(|s| *s >= 0.05)
        {
            return (Some((new_tok as f64 / dur_s) as f32), "est".into());
        }
    }
    if let Some(last) = model.prompt_last.filter(|v| v.is_finite() && *v > 0.0) {
        return (Some(last as f32), "last".into());
    }
    (None, "idle".into())
}

fn estimate_ctx_scanned_tps(model: &TtyModel) -> Option<f32> {
    let req = model.requests.first()?;
    let dur_s = parse_dur_seconds(&req.dur).filter(|s| *s >= 0.05)?;
    (req.input_tok > 0).then(|| (req.input_tok as f64 / dur_s) as f32)
}

fn compute_cache_leverage(
    model: &TtyModel,
    session_prompt: u64,
    session_cached: u64,
) -> (Option<f32>, Option<f32>) {
    let mut p_sum = 0u64;
    let mut c_sum = 0u64;
    for req in model.requests.iter().take(8) {
        if !req.cached_unknown && req.input_tok > 0 {
            p_sum = p_sum.saturating_add(req.input_tok);
            c_sum = c_sum.saturating_add(req.cached_tok.min(req.input_tok));
        }
    }
    let (p, c) = if p_sum > 0 {
        (p_sum, c_sum)
    } else if session_prompt > 0 {
        (session_prompt, session_cached.min(session_prompt))
    } else {
        return (None, None);
    };
    let hit = (c as f64 / p as f64 * 100.0) as f32;
    let new_tok = p.saturating_sub(c).max(1);
    let reuse = (p as f64 / new_tok as f64) as f32;
    (Some(hit), Some(reuse))
}

fn build_spec_summary(llama: &LlamaView) -> String {
    let mut parts = Vec::new();
    for m in &llama.models {
        if let Some(pm) = m.backend.as_ref().and_then(|b| b.engine.spec_permille) {
            parts.push(format!("{} spec {:.0}%", m.name, f32::from(pm) / 10.0));
        }
    }
    if parts.is_empty() {
        String::new()
    } else {
        parts.join(" | ")
    }
}

fn build_lanes(
    sample: &WatchSample,
    llama: &LlamaView,
    detail: &LlamaDetail,
    model: &TtyModel,
    history: &mut DashHistory,
    gpu_w: Option<f64>,
) -> Vec<DashLane> {
    let mut lanes = Vec::new();
    for (idx, info) in llama.models.iter().take(MAX_LANES).enumerate() {
        let series = detail.series.iter().find(|s| s.model == info.name);
        let id = series
            .map(|s| s.id.clone())
            .unwrap_or_else(|| info.name.clone());
        let backend_name = info
            .backend
            .as_ref()
            .map(|b| b.kind.short_name().to_ascii_uppercase())
            .unwrap_or_else(|| "ENGINE".into());

        // Match per-model slots if present.
        let model_slots: Vec<DashSlot> = detail
            .slots
            .iter()
            .filter(|s| s.model == info.name)
            .take(MAX_LANE_SLOTS)
            .map(|s| {
                let phase = if s.is_processing {
                    if s.n_decoded > 0 { "DECODE" } else { "PREFILL" }
                } else {
                    "IDLE"
                };
                let ctx_cap = s.n_ctx.unwrap_or(0).max(1);
                let new_tok = s.n_prompt_tokens_processed;
                let prompt_held = s.ctx_prompt.unwrap_or(s.n_prompt_tokens);
                let cached_tok = prompt_held.saturating_sub(new_tok);
                let out_tok = s.n_decoded;
                let cached_pct = ((cached_tok as f64 / ctx_cap as f64) * 100.0).min(100.0) as u8;
                let new_pct = ((new_tok as f64 / ctx_cap as f64) * 100.0)
                    .min(f64::from(100u8.saturating_sub(cached_pct)))
                    as u8;
                let out_pct = ((out_tok as f64 / ctx_cap as f64) * 100.0)
                    .min(f64::from(100u8.saturating_sub(cached_pct + new_pct)))
                    as u8;
                let used = cached_tok.saturating_add(new_tok).saturating_add(out_tok);
                let ctx_text = if s.n_ctx.is_some() {
                    format!("{}/{}", compact_count(used), compact_count(ctx_cap))
                } else {
                    compact_count(used)
                };
                DashSlot {
                    id: format!("s{}", s.id).chars().take(16).collect(),
                    phase: phase.into(),
                    cached_pct,
                    new_pct,
                    out_pct,
                    ctx_text,
                    rate_text: if s.is_processing {
                        format!("{} out", compact_count(out_tok))
                    } else {
                        "--".into()
                    },
                    beats: out_tok as u32,
                }
            })
            .collect();

        let slot_running = model_slots.iter().filter(|s| s.phase != "IDLE").count() as u32;
        let running = info
            .backend
            .as_ref()
            .and_then(|b| b.running)
            .or_else(|| series.and_then(|s| s.running))
            .map(u32::from)
            .unwrap_or(slot_running)
            .max(slot_running);
        let queued = info
            .backend
            .as_ref()
            .and_then(|b| b.queued)
            .or_else(|| series.and_then(|s| s.waiting))
            .map(u32::from)
            .unwrap_or(0);
        let kv_pct = info
            .backend
            .as_ref()
            .and_then(|b| b.kv_permille)
            .or_else(|| series.and_then(|s| s.kv_permille))
            .map(|p| f32::from(p) / 10.0);

        // Compute token delta pulse for cadence waveform.
        let gen_now = series.and_then(|s| s.generation_tokens).unwrap_or(0);
        let prev_gen = history
            .last_gen_tokens
            .insert(id.clone(), gen_now)
            .unwrap_or(gen_now);
        let gen_delta = gen_now.saturating_sub(prev_gen);

        let recent_for_model = model
            .requests
            .iter()
            .find(|r| r.model == id || r.model == info.name);
        let recent_live = recent_for_model.is_some_and(|r| r.live);

        // Match GPU card hint by label substring in model id or active GPU fallback.
        let full_name_str = info.full_name.as_deref().unwrap_or(&info.name);
        let matched_gpu = sample.gpu_devices.iter().find(|g| {
            !g.label.is_empty()
                && (id
                    .to_ascii_lowercase()
                    .contains(&g.label.to_ascii_lowercase())
                    || full_name_str
                        .to_ascii_lowercase()
                        .contains(&g.label.to_ascii_lowercase()))
        });
        let gpu_tag = matched_gpu
            .map(|g| format!("GPU{} {}", g.identity.index, g.label))
            .unwrap_or_else(|| {
                if sample.gpu_devices.len() == 1 {
                    let g = &sample.gpu_devices[0];
                    format!("GPU0 {}", g.label)
                } else {
                    format!("MODEL {}", idx + 1)
                }
            });
        let vram_gb = matched_gpu
            .and_then(|g| g.extra.vram_used)
            .map(|b| b as f32 / (1024.0 * 1024.0 * 1024.0));

        let gpu_busy = matched_gpu.is_some_and(|g| g.util_pct.is_some_and(|u| u >= 15.0));
        let active = running > 0 || recent_live || gen_delta > 0 || gpu_busy;

        // Build cadence waveform when engine has no slots.
        let cadence = if model_slots.is_empty() {
            let level = if gen_delta > 0 {
                (25 + (gen_delta * 4).min(75)) as u8
            } else if active {
                matched_gpu
                    .and_then(|g| g.util_pct)
                    .map(|u| u.round().clamp(15.0, 95.0) as u8)
                    .unwrap_or(55)
            } else {
                0
            };
            history.push_cadence(&id, level)
        } else {
            Vec::new()
        };

        // Specs line (context, quant, spec accept, req counts).
        let mut spec_bits = Vec::new();
        if let Some(d) = &info.detail {
            if let Some(ctx) = d.ctx {
                spec_bits.push(format!("ctx {}", compact_count(u64::from(ctx))));
            }
            if let Some(q) = &d.quant {
                spec_bits.push(q.clone());
            }
            if let Some(kv) = &d.kv_k {
                spec_bits.push(format!("kv {kv}"));
            }
        }
        if let Some(pm) = info.backend.as_ref().and_then(|b| b.engine.spec_permille) {
            spec_bits.push(format!("spec {:.1}%", f32::from(pm) / 10.0));
        }
        if let Some(s) = series {
            let ok = s.requests_ok.unwrap_or(0);
            let err = s.requests_error.unwrap_or(0);
            if ok > 0 || err > 0 {
                spec_bits.push(format!("{ok} reqs ({err} err)"));
            }
        }

        // Per-lane rate + yield summary.
        let rate_text = if let Some(req) = recent_for_model {
            let eff = req.gen_tps.or_else(|| {
                parse_dur_seconds(&req.dur)
                    .filter(|s| *s >= 0.05 && req.output_tok > 0)
                    .map(|s| req.output_tok as f64 / s)
            });
            let card_w = matched_gpu
                .and_then(|g| g.extra.power_mw)
                .map(|mw| f64::from(mw) / 1000.0)
                .or(gpu_w);
            let mut parts = Vec::new();
            if let Some(tps) = eff {
                let prefix = if req.gen_tps.is_some() { "" } else { "~" };
                parts.push(format!("{prefix}{tps:.0} t/s"));
                if let Some(w) = card_w.filter(|w| *w >= 5.0) {
                    parts.push(format!("{:.2} t/J", tps / w));
                }
            }
            if !req.cached_unknown && req.input_tok > 0 {
                let hit = (req.cached_tok as f64 / req.input_tok as f64) * 100.0;
                parts.push(format!("{hit:.0}% hit"));
            }
            if parts.is_empty() {
                if active {
                    "active".into()
                } else {
                    "ready".into()
                }
            } else {
                parts.join(" | ")
            }
        } else if active {
            "active".into()
        } else {
            "ready".into()
        };

        lanes.push(DashLane {
            id: sanitize(&id, 88),
            name: sanitize(full_name_str, 88),
            engine: sanitize(&backend_name, 28),
            active,
            gpu_tag: sanitize(&gpu_tag, 28),
            vram_gb,
            specs: sanitize(&spec_bits.join(" | "), 120),
            running,
            queued,
            kv_pct,
            rate_text: sanitize(&rate_text, 60),
            slots: model_slots,
            cadence,
        });
    }
    lanes
}

fn build_recent(model: &TtyModel, gpu_w: Option<f64>) -> Vec<DashRecentRow> {
    model
        .requests
        .iter()
        .take(MAX_RECENT_ROWS)
        .map(|r| {
            let new_tok = r.input_tok.saturating_sub(r.cached_tok);
            let (write_tps, write_approx) = if let Some(rate) = r.gen_tps {
                (Some(rate as f32), r.gen_measured)
            } else if r.output_tok > 0
                && let Some(dur_s) = parse_dur_seconds(&r.dur).filter(|s| *s >= 0.05)
            {
                (Some((r.output_tok as f64 / dur_s) as f32), true)
            } else {
                (None, false)
            };
            let yield_tok_j = match (write_tps, gpu_w.filter(|w| *w >= 5.0)) {
                (Some(tps), Some(w)) if tps > 0.0 => Some((f64::from(tps) / w) as f32),
                _ => None,
            };
            let state = if r.err {
                "ERR".into()
            } else if r.live {
                if r.inflight.is_some_and(|i| !i.decoding) {
                    "PREFILL".into()
                } else {
                    "LIVE".into()
                }
            } else {
                "OK".into()
            };
            let time_short = r.time.split_whitespace().last().unwrap_or(&r.time);
            DashRecentRow {
                id: r.id,
                time: sanitize(time_short, 24),
                model: sanitize(&r.model, 88),
                live: r.live,
                state,
                prompt_tok: r.input_tok,
                cached_tok: r.cached_tok,
                cached_unknown: r.cached_unknown,
                new_tok,
                output_tok: r.output_tok,
                write_tps,
                write_approx,
                yield_tok_j,
                dur: sanitize(&r.dur, 20),
                err: r.err,
            }
        })
        .collect()
}

fn compact_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 10_000 {
        format!("{}k", n / 1000)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1000.0)
    } else {
        n.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idle_facts(
        write: &WriteRate,
        running: u32,
        prefilling: u32,
        effort: Option<f32>,
    ) -> StateFacts {
        StateFacts {
            model_loading: false,
            watch_state: WatchState::Ready,
            running,
            prefilling,
            write_tps: write.tps,
            write_is_live: write.is_live,
            effort_pct: effort,
            active_lanes: 0,
            has_models: true,
        }
    }

    #[test]
    fn finished_openai_fallback_reports_ready() {
        // A finished row's `~tokens/dur` estimate is history, not activity.
        let write = WriteRate {
            tps: Some(446.0),
            src: "~3.3k/7.4s".into(),
            is_live: false,
        };
        assert!(!write.is_live);
        let facts = idle_facts(&write, 0, 0, Some(4.0));
        assert_eq!(resolve_state_word(&facts), "ready");
    }

    #[test]
    fn active_prefill_reports_crunching() {
        let write = WriteRate {
            tps: None,
            src: "idle".into(),
            is_live: false,
        };
        let facts = idle_facts(&write, 0, 1, Some(4.0));
        assert_eq!(resolve_state_word(&facts), "crunching");
    }

    #[test]
    fn live_streaming_rate_reports_crunching() {
        let write = WriteRate {
            tps: Some(100.0),
            src: "live".into(),
            is_live: true,
        };
        let facts = idle_facts(&write, 0, 0, Some(4.0));
        assert_eq!(resolve_state_word(&facts), "crunching");
    }
}
