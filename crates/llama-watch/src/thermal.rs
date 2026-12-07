//! Normalized Thermal Strain, per-device Compute Effort, and roofline diagnosis.
//!
//! Calibrated so `100 %` represents sustained heavy work and `125 %` represents
//! blazing peak heat — matching `llama-light`'s `0..=125` heated-metal-bar scale:
//! - GPUs:    35 °C → 70 °C (100 %), 79 °C (125 %)
//! - CPU:     48 °C → 82 °C (100 %), 91 °C (125 %)
//! - Coolant: 27 °C → 38 °C (100 %), 41 °C (125 %)
//! - NVMe:    40 °C → 65 °C (100 %), 71 °C (125 %)
//! - Board / NIC / Other: 40 °C → 75 °C (100 %), 84 °C (125 %)

use llama_core::wire::{ACTIVITY_MAX_PCT, MAX_SOURCE_LABEL_CHARS};

use crate::collector::GpuDeviceTelemetry;
use crate::sources::chips::Kind;
use crate::sources::temps::TempReading;

/// NVML throttle bitmasks we surface as human-readable badges.
pub const THROTTLE_GPU_IDLE: u64 = 0x0000_0000_0000_0001;
pub const THROTTLE_SW_POWER_CAP: u64 = 0x0000_0000_0000_0004;
pub const THROTTLE_HW_SLOWDOWN: u64 = 0x0000_0000_0000_0008;
pub const THROTTLE_SW_THERMAL: u64 = 0x0000_0000_0000_0020;
pub const THROTTLE_HW_THERMAL: u64 = 0x0000_0000_0000_0040;
pub const THROTTLE_HW_POWER_BRAKE: u64 = 0x0000_0000_0000_0080;

/// Normalized thermal strain across every monitored sensor.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ThermalState {
    /// Highest normalized strain across all devices, `0.0..=125.0`.
    pub thermal_pct: Option<f32>,
    /// Short printable ASCII label naming the hottest-strain winner (`"3090 76C"`).
    pub thermal_source: Option<String>,
    /// Raw hottest temperature across all monitored sensors, °C.
    pub hottest_c: Option<f32>,
}

/// Instantaneous per-device compute / memory-bandwidth / power effort.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EffortState {
    /// Highest single-device effort, `0.0..=100.0`.
    pub effort_pct: Option<f32>,
    /// Short printable ASCII label naming the busiest bottleneck (`"3090 SM"`, `"3090 MEM"`).
    pub effort_source: Option<String>,
}

/// Normalize `temp_c` onto `0..=125` where `cool_c` is 0 % and `hot_c` is 100 %.
#[must_use]
pub fn normalize_temp(temp_c: f32, cool_c: f32, hot_c: f32) -> f32 {
    if !temp_c.is_finite() || hot_c <= cool_c {
        return 0.0;
    }
    (((temp_c - cool_c) / (hot_c - cool_c)) * 100.0).clamp(0.0, ACTIVITY_MAX_PCT)
}

/// `(cool_c, hot_c)` reference pair for a sensor kind.
#[must_use]
pub fn kind_range(kind: Kind) -> (f32, f32) {
    match kind {
        Kind::Gpu => (35.0, 70.0),
        Kind::Cpu => (48.0, 82.0),
        Kind::Coolant => (27.0, 38.0),
        Kind::Nvme | Kind::Disk => (40.0, 65.0),
        Kind::Board | Kind::Memory | Kind::Nic | Kind::Wifi | Kind::Acpi | Kind::Other => {
            (40.0, 75.0)
        }
    }
}

/// Short ASCII sensor tag like `"3090 76C"` bounded to [`MAX_SOURCE_LABEL_CHARS`].
fn format_temp_source(prefix: &str, temp_c: f32) -> String {
    let suffix = format!(" {}C", temp_c.round() as i32);
    let max_prefix = MAX_SOURCE_LABEL_CHARS.saturating_sub(suffix.len());
    let clean: String = prefix
        .chars()
        .filter(|c| c.is_ascii() && !c.is_ascii_control())
        .take(max_prefix)
        .collect();
    let clean = clean.trim();
    if clean.is_empty() {
        format!("HOT{}C", temp_c.round() as i32)
    } else {
        format!("{clean}{suffix}")
    }
}

/// Short chip label for a temperature row when forming `thermal_source`.
fn short_temp_chip(reading: &TempReading) -> String {
    match reading.kind {
        Kind::Cpu => "CPU".into(),
        Kind::Coolant => "COOL".into(),
        Kind::Gpu => "GPU".into(),
        Kind::Nvme | Kind::Disk => {
            if let Some(rest) = reading.chip.strip_prefix("nvme-") {
                format!("NV-{}", rest.chars().take(4).collect::<String>())
            } else {
                "NVMe".into()
            }
        }
        Kind::Nic | Kind::Wifi => "NIC".into(),
        Kind::Board | Kind::Memory | Kind::Acpi => "VRM".into(),
        Kind::Other => reading.chip.chars().take(6).collect(),
    }
}

/// Compute normalized [`ThermalState`] across individual GPUs, host temps, and coolant.
#[must_use]
pub fn compute_thermal(
    gpus: &[GpuDeviceTelemetry],
    temps: Option<&[TempReading]>,
    cpu_c: Option<f32>,
    coolant_c: Option<f32>,
    gpu_c: Option<f32>,
) -> ThermalState {
    let mut best_strain: Option<(f32, String)> = None;
    let mut hottest: Option<f32> = None;

    let mut consider = |label: String, c: f32, cool: f32, hot: f32| {
        if !c.is_finite() || !(-20.0..=150.0).contains(&c) {
            return;
        }
        hottest = Some(hottest.map_or(c, |prev| prev.max(c)));
        let strain = normalize_temp(c, cool, hot);
        if best_strain
            .as_ref()
            .is_none_or(|(prev, _)| strain > *prev + 0.01)
        {
            best_strain = Some((strain, format_temp_source(&label, c)));
        }
    };

    // Individual GPUs first (prefer per-card labels like "3090" / "V100").
    let mut saw_gpu = false;
    for gpu in gpus {
        if let Some(c) = gpu.temp_c {
            saw_gpu = true;
            let lbl = if gpu.label.is_empty() {
                format!("GPU{}", gpu.identity.index)
            } else {
                gpu.label.clone()
            };
            consider(lbl, c, 35.0, 70.0);
        }
    }
    if !saw_gpu && let Some(c) = gpu_c {
        consider("GPU".into(), c, 35.0, 70.0);
    }

    // All discovered hwmon temps (skip duplicate generic "gpu" row if per-card GPUs were present,
    // and skip NVMe Sensor 1/2 which duplicate Composite).
    if let Some(rows) = temps {
        for r in rows {
            if saw_gpu && r.kind == Kind::Gpu {
                continue;
            }
            if matches!(r.kind, Kind::Nvme | Kind::Disk)
                && (r.sensor.eq_ignore_ascii_case("Sensor 1")
                    || r.sensor.eq_ignore_ascii_case("Sensor 2"))
            {
                continue;
            }
            let c = r.tenths as f32 / 10.0;
            let (cool, hot) = kind_range(r.kind);
            consider(short_temp_chip(r), c, cool, hot);
        }
    } else {
        if let Some(c) = cpu_c {
            consider("CPU".into(), c, 48.0, 82.0);
        }
        if let Some(c) = coolant_c {
            consider("COOL".into(), c, 27.0, 38.0);
        }
    }

    match best_strain {
        Some((strain, source)) => ThermalState {
            thermal_pct: Some(strain),
            thermal_source: Some(source),
            hottest_c: hottest,
        },
        None => ThermalState {
            thermal_pct: None,
            thermal_source: None,
            hottest_c: hottest,
        },
    }
}

/// Compute per-device instantaneous [`EffortState`] (0..=100 %).
///
/// Evaluates each GPU independently (`max(sm_util, mem_bw_util, per_card_power_frac)`)
/// alongside `cpu_topk_pct`, avoiding multi-GPU summed-watt distortion.
#[must_use]
pub fn compute_effort(
    gpus: &[GpuDeviceTelemetry],
    gpu_pct_fallback: Option<f32>,
    cpu_topk_pct: Option<f32>,
    gpu_idle_w: f64,
) -> EffortState {
    let mut best: Option<(f32, String)> = None;

    let mut consider = |pct: f32, source: String| {
        if !pct.is_finite() {
            return;
        }
        let clamped = pct.clamp(0.0, 100.0);
        if best.as_ref().is_none_or(|(prev, _)| clamped > *prev) {
            let clean: String = source
                .chars()
                .filter(|c| c.is_ascii() && !c.is_ascii_control())
                .take(MAX_SOURCE_LABEL_CHARS)
                .collect();
            best = Some((clamped, clean));
        }
    };

    if gpus.is_empty() {
        if let Some(pct) = gpu_pct_fallback {
            consider(pct, "GPU SM".into());
        }
    } else {
        for gpu in gpus {
            let lbl = if gpu.label.is_empty() {
                format!("GPU{}", gpu.identity.index)
            } else {
                gpu.label.clone()
            };
            if let Some(sm) = gpu.util_pct {
                consider(sm, format!("{lbl} SM"));
            }
            if let Some(mem) = gpu.mem_util_pct {
                consider(mem, format!("{lbl} MEM"));
            }
            if let (Some(w_mw), Some(lim_mw)) = (gpu.extra.power_mw, gpu.extra.power_limit_mw) {
                let w = f64::from(w_mw) / 1000.0;
                let lim = f64::from(lim_mw) / 1000.0;
                if lim > gpu_idle_w + 5.0 {
                    let frac = ((w - gpu_idle_w) / (lim - gpu_idle_w)).clamp(0.0, 1.0) * 100.0;
                    consider(frac as f32, format!("{lbl} PWR"));
                }
            }
        }
    }

    if let Some(cpu) = cpu_topk_pct {
        consider(cpu, "CPU".into());
    }

    match best {
        Some((pct, src)) => EffortState {
            effort_pct: Some(pct),
            effort_source: Some(src),
        },
        None => EffortState::default(),
    }
}

/// Short human-readable throttle badge from NVML active throttle reason bits.
#[must_use]
pub fn throttle_label(
    bits: Option<u64>,
    util_pct: Option<f32>,
    mem_util_pct: Option<f32>,
) -> &'static str {
    let b = bits.unwrap_or(0);
    if b & (THROTTLE_HW_THERMAL | THROTTLE_SW_THERMAL) != 0 {
        return "THERM";
    }
    if b & THROTTLE_HW_POWER_BRAKE != 0 {
        return "PWR-BRK";
    }
    if b & THROTTLE_HW_SLOWDOWN != 0 {
        return "HW-SLOW";
    }
    if b & THROTTLE_SW_POWER_CAP != 0 {
        return "PWR-CAP";
    }
    if mem_util_pct.is_some_and(|m| m >= 75.0) && util_pct.is_some_and(|s| s < 75.0) {
        return "MEM-BW";
    }
    if util_pct.is_some_and(|s| s >= 10.0) || mem_util_pct.is_some_and(|m| m >= 10.0) {
        return "ACTIVE";
    }
    "IDLE"
}

/// One-line plain-English roofline diagnosis for the Yield card.
#[must_use]
pub fn roofline_summary(
    gpus: &[GpuDeviceTelemetry],
    thermal: &ThermalState,
    coolant_c: Option<f32>,
    io_psi: Option<f32>,
) -> String {
    let mut active_parts = Vec::new();
    for gpu in gpus {
        let lbl = if gpu.label.is_empty() {
            format!("GPU{}", gpu.identity.index)
        } else {
            gpu.label.clone()
        };
        let badge = throttle_label(gpu.throttle_bits, gpu.util_pct, gpu.mem_util_pct);
        if badge != "IDLE" {
            let w_str = gpu
                .extra
                .power_mw
                .map(|mw| format!(" @ {}W", (mw + 500) / 1000))
                .unwrap_or_default();
            let sm = gpu.util_pct.map(|v| v.round() as i32).unwrap_or(0);
            let mem = gpu.mem_util_pct.map(|v| v.round() as i32);
            let rates = match mem {
                Some(m) => format!(" (SM {sm}% · MEM {m}%)"),
                None => format!(" (SM {sm}%)"),
            };
            active_parts.push(format!("{lbl} {badge}{w_str}{rates}"));
        }
    }

    if active_parts.is_empty() {
        let cool = coolant_c
            .map(|c| format!(", coolant {c:.1}C"))
            .unwrap_or_default();
        return format!("IDLE — models warm in VRAM{cool}");
    }

    let mut line = active_parts.join(" | ");
    if let Some(psi) = io_psi
        && psi >= 10.0
    {
        line.push_str(&format!(" · IO PSI {psi:.1}%"));
    }
    if let (Some(tp), Some(src)) = (thermal.thermal_pct, thermal.thermal_source.as_deref())
        && tp >= 105.0
        && !line.contains(src)
    {
        line.push_str(&format!(" · HOT {src}"));
    }
    line.chars().take(124).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collector::GpuExtra;
    use crate::sources::gpu::GpuDeviceIdentity;

    #[allow(clippy::too_many_arguments)]
    fn make_gpu(
        index: u32,
        label: &str,
        sm: f32,
        mem: f32,
        c: f32,
        w: u32,
        lim: u32,
        throttle: u64,
    ) -> GpuDeviceTelemetry {
        GpuDeviceTelemetry {
            identity: GpuDeviceIdentity {
                index,
                uuid: Some(format!("GPU-{index}")),
                pci_bus_id: Some(format!("0000:0{index}:00.0")),
                name: Some(label.into()),
            },
            label: label.into(),
            util_pct: Some(sm),
            mem_util_pct: Some(mem),
            temp_c: Some(c),
            extra: GpuExtra {
                vram_used: None,
                vram_total: None,
                power_mw: Some(w * 1000),
                power_limit_mw: Some(lim * 1000),
            },
            mem_temp_c: None,
            sm_mhz: Some(1800),
            mem_mhz: Some(9500),
            fan_pct: Some(100),
            throttle_bits: Some(throttle),
            fan_rpm: None,
            fan_pwm: None,
        }
    }

    #[test]
    fn thermal_strain_hits_overdrive_for_hot_3090_while_ignoring_idle_v100() {
        let gpus = vec![
            make_gpu(0, "V100", 0.0, 0.0, 42.0, 35, 100, 0),
            make_gpu(1, "3090", 98.0, 55.0, 76.0, 299, 300, THROTTLE_SW_POWER_CAP),
        ];
        let state = compute_thermal(&gpus, None, Some(76.0), Some(35.0), Some(76.0));
        let pct = state.thermal_pct.expect("thermal_pct");
        // (76 - 35) / (70 - 35) * 100 = 117.14%
        assert!(pct > 116.0 && pct < 118.5, "got {pct}");
        assert_eq!(state.thermal_source.as_deref(), Some("3090 76C"));
        assert_eq!(state.hottest_c, Some(76.0));
    }

    #[test]
    fn hot_nvme_beats_mild_gpu_on_normalized_strain() {
        let gpus = vec![make_gpu(1, "3090", 44.0, 93.0, 64.0, 190, 300, 0)];
        let temps = vec![TempReading {
            chip: "nvme-863e".into(),
            sensor: "Composite".into(),
            input: "temp1".into(),
            labelled: true,
            kind: Kind::Nvme,
            tenths: 730,
            max_tenths: None,
            crit_tenths: None,
        }];
        let state = compute_thermal(&gpus, Some(&temps), Some(72.0), Some(32.5), Some(64.0));
        // NVMe 73C on 40..65 -> 132% clamped to 125%
        assert_eq!(state.thermal_pct, Some(125.0));
        assert_eq!(state.thermal_source.as_deref(), Some("NV-863e 73C"));
    }

    #[test]
    fn effort_surfaces_mem_bw_bound_gpu() {
        let gpus = vec![make_gpu(1, "3090", 44.0, 93.0, 64.0, 190, 300, 0)];
        let effort = compute_effort(&gpus, Some(44.0), Some(16.0), 24.0);
        assert_eq!(effort.effort_pct, Some(93.0));
        assert_eq!(effort.effort_source.as_deref(), Some("3090 MEM"));
        assert_eq!(throttle_label(Some(0), Some(44.0), Some(93.0)), "MEM-BW");
    }
}
