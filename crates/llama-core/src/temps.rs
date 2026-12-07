//! Every host temperature a snapshot carries, as one clean, shared list.
//!
//! The pixel dashboard (`llama-screen`) and the terminal dashboard
//! (`llama-view`) both draw a TEMPS card from [`collect_all_temps`], so a
//! sensor is named and coloured the same way in both. Nothing is dropped:
//! every GPU die and memory sensor and every `snap.temps` row comes out,
//! with the legacy `gpu`/`gpu` row folded into the per-GPU rows so the
//! largest GPU reading is never shown twice.
//!
//! Labels are minimal (`Tctl`, `CCD1`, `NV0`, `NV0s1`, `VRM`, `NIC2`, ...),
//! at most [`MAX_LABEL_CHARS`] columns, and each row carries a normalized
//! thermal strain on the same 0..=125 scale as `host.thermal_pct`: 100 is
//! sustained heavy heat, 125 is blazing peak.

use crate::wire::{GpuWire, TempWire, WireSnapshot};

/// Longest label this collector emits, in columns.
pub const MAX_LABEL_CHARS: usize = 8;

/// One temperature row for a TEMPS card.
#[derive(Clone, Debug, PartialEq)]
pub struct TempEntry {
    /// Minimal display label, at most [`MAX_LABEL_CHARS`] characters.
    pub label: String,
    /// Temperature in degrees Celsius.
    pub celsius: f32,
    /// Normalized thermal strain, 0.0..=125.0.
    pub strain_pct: f32,
    /// Draw one decimal place (coolant reads finer than a board sensor).
    pub show_tenths: bool,
}

/// Temperature range that maps to 0..=100% thermal strain.
type Range = (f32, f32);

const GPU_DIE: Range = (35.0, 70.0);
const GPU_JUNCTION: Range = (45.0, 90.0);
const CPU: Range = (48.0, 82.0);
const COOLANT: Range = (27.0, 38.0);
const NVME: Range = (40.0, 65.0);
const BOARD: Range = (40.0, 75.0);

/// Collect every temperature the snapshot carries, GPUs first, in a stable
/// order, with crisp labels and normalized strain.
#[must_use]
pub fn collect_all_temps(snap: &WireSnapshot) -> Vec<TempEntry> {
    let mut out = Vec::new();
    let mut emitted_gpu_die = false;

    if snap.gpus.is_empty() {
        if let Some(celsius) = snap.host.gpu_c {
            out.push(entry("GPU", celsius, GPU_DIE, false));
            emitted_gpu_die = true;
        }
    } else {
        for gpu in &snap.gpus {
            push_gpu(&mut out, gpu, &mut emitted_gpu_die);
        }
    }

    let mut nvme_chips: Vec<(String, usize)> = Vec::new();
    let mut nics = 0usize;
    for temp in &snap.temps {
        let celsius = f32::from(temp.tenths) / 10.0;
        if temp.chip == "gpu" && temp.sensor == "gpu" && emitted_gpu_die {
            // The legacy max-GPU row would repeat a row emitted above.
            continue;
        }
        let (label, range, tenths) = label_for(temp, &mut nvme_chips, &mut nics);
        out.push(entry(label, celsius, range, tenths));
    }

    if snap.temps.is_empty() {
        if let Some(celsius) = snap.host.cpu_c {
            out.push(entry("CPU", celsius, CPU, false));
        }
        if let Some(celsius) = snap.host.coolant_c {
            out.push(entry("COOL", celsius, COOLANT, true));
        }
    }

    out
}

fn push_gpu(out: &mut Vec<TempEntry>, gpu: &GpuWire, emitted_die: &mut bool) {
    let base = if gpu.label.trim().is_empty() {
        format!("GPU{}", gpu.index)
    } else {
        compact(gpu.label.trim(), MAX_LABEL_CHARS - 1)
    };
    if let Some(celsius) = gpu.gpu_c {
        out.push(entry(base.clone(), celsius, GPU_DIE, false));
        *emitted_die = true;
    }
    if let Some(celsius) = gpu.mem_temp_c {
        out.push(entry(format!("{base}M"), celsius, GPU_JUNCTION, false));
    }
}

fn entry(label: impl Into<String>, celsius: f32, range: Range, show_tenths: bool) -> TempEntry {
    TempEntry {
        label: compact(&label.into(), MAX_LABEL_CHARS),
        celsius,
        strain_pct: strain(celsius, range),
        show_tenths,
    }
}

fn strain(celsius: f32, (lo, hi): Range) -> f32 {
    if !celsius.is_finite() {
        return 0.0;
    }
    ((celsius - lo) / (hi - lo) * 100.0).clamp(0.0, 125.0)
}

/// Classify one hwmon row and name it.
fn label_for(
    temp: &TempWire,
    nvme_chips: &mut Vec<(String, usize)>,
    nics: &mut usize,
) -> (String, Range, bool) {
    let chip = temp.chip.as_str();
    let sensor = temp.sensor.trim();

    if matches!(chip, "k10temp" | "coretemp" | "zenpower") {
        return (cpu_label(sensor), CPU, false);
    }
    if is_cool_chip(chip) {
        return ("COOL".to_string(), COOLANT, true);
    }
    if chip.starts_with("nvme") {
        let index = nvme_index(nvme_chips, chip);
        return (nvme_label(index, sensor), NVME, false);
    }
    if is_board_chip(chip) {
        return (board_label(sensor), BOARD, false);
    }
    if is_nic_chip(chip) {
        *nics += 1;
        let label = if *nics == 1 {
            "NIC".to_string()
        } else {
            format!("NIC{nics}")
        };
        return (label, BOARD, false);
    }
    (generic_label(chip, sensor), BOARD, false)
}

fn is_cool_chip(chip: &str) -> bool {
    chip.starts_with("z53")
        || chip.contains("kraken")
        || chip.contains("aquacomputer")
        || chip.contains("corsaircpro")
}

fn is_board_chip(chip: &str) -> bool {
    chip.starts_with("nct") || chip.starts_with("it87") || chip.starts_with("w83")
}

fn is_nic_chip(chip: &str) -> bool {
    ["r8169", "igc", "igb", "ixgbe", "mlx", "iwlwifi"]
        .iter()
        .any(|prefix| chip.starts_with(prefix))
}

fn cpu_label(sensor: &str) -> String {
    if sensor.eq_ignore_ascii_case("Tctl") {
        return "Tctl".to_string();
    }
    if sensor.eq_ignore_ascii_case("Tdie") {
        return "Tdie".to_string();
    }
    if let Some(rest) = strip_ci(sensor, "Tccd") {
        return format!("CCD{rest}");
    }
    if let Some(rest) = strip_ci(sensor, "Package id ") {
        if rest == "0" {
            return "CPU".to_string();
        }
        return format!("PKG{rest}");
    }
    if let Some(rest) = strip_ci(sensor, "Core ") {
        return format!("C{rest}");
    }
    short_sensor(sensor)
}

/// Stable NVMe drive index: two `nvme-xxxxxxxx` chips are `NV0` and `NV1`
/// however their sensors interleave.
fn nvme_index(chips: &mut Vec<(String, usize)>, chip: &str) -> usize {
    if let Some((_, index)) = chips.iter().find(|(name, _)| name == chip) {
        return *index;
    }
    let index = chips.len();
    chips.push((chip.to_string(), index));
    index
}

fn nvme_label(index: usize, sensor: &str) -> String {
    if sensor.eq_ignore_ascii_case("Composite") {
        return format!("NV{index}");
    }
    if let Some(rest) = strip_ci(sensor, "Sensor ") {
        return format!("NV{index}s{rest}");
    }
    compact(
        &format!("NV{index}:{}", short_sensor(sensor)),
        MAX_LABEL_CHARS,
    )
}

fn board_label(sensor: &str) -> String {
    if sensor.eq_ignore_ascii_case("SYSTIN") {
        return "SYS".to_string();
    }
    if sensor.eq_ignore_ascii_case("CPUTIN") {
        return "CPUTIN".to_string();
    }
    if let Some(rest) = strip_ci(sensor, "AUXTIN") {
        if rest == "1" {
            return "VRM".to_string();
        }
        return format!("AUX{rest}");
    }
    short_sensor(sensor)
}

fn generic_label(chip: &str, sensor: &str) -> String {
    let short_chip = if chip.len() > MAX_LABEL_CHARS {
        compact(chip, MAX_LABEL_CHARS)
    } else {
        chip.to_string()
    };
    if sensor.eq_ignore_ascii_case("temp1") || sensor.eq_ignore_ascii_case(chip) {
        return short_chip;
    }
    compact(
        &format!("{short_chip}:{}", short_sensor(sensor)),
        MAX_LABEL_CHARS,
    )
}

/// A sensor name with no known meaning: `tempN` becomes `TN`, anything else
/// is compacted.
fn short_sensor(sensor: &str) -> String {
    if let Some(rest) = strip_ci(sensor, "temp")
        && !rest.is_empty()
    {
        return compact(&format!("T{rest}"), MAX_LABEL_CHARS);
    }
    compact(sensor, MAX_LABEL_CHARS)
}

/// Case-insensitive ASCII prefix strip, returning the untouched remainder.
/// Uses [`str::get`] so multi-byte UTF-8 characters straddling `prefix.len()`
/// never panic.
fn strip_ci<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    let head = text.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix)
        .then_some(&text[prefix.len()..])
}

/// Cut `text` to at most `max` characters, without an ellipsis: a label is
/// a static identifier, not prose.
fn compact(text: &str, max: usize) -> String {
    text.chars()
        .take(max)
        .map(|ch| if ch == ' ' { '_' } else { ch })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{Ai, AiWire, Host, SCHEMA, Tokens};

    fn snapshot(gpus: Vec<GpuWire>, temps: Vec<TempWire>, host: Host) -> WireSnapshot {
        WireSnapshot {
            schema: SCHEMA,
            run_id: 0,
            seq: 0,
            t_mono_ns: 0,
            t_wall_ms: 0,
            host,
            gpus,
            ai: Ai {
                state: AiWire::Idle,
                models: Vec::new(),
            },
            tokens: Tokens {
                decoded_total: None,
                prompt_total: None,
            },
            fans: Vec::new(),
            fan_rows: Vec::new(),
            temps,
            sources: None,
            suspected_loads: Vec::new(),
        }
    }

    fn temp(chip: &str, sensor: &str, tenths: i16) -> TempWire {
        TempWire {
            chip: chip.to_string(),
            sensor: sensor.to_string(),
            tenths,
        }
    }

    fn gpu(index: u32, label: &str, die: Option<f32>, mem: Option<f32>) -> GpuWire {
        GpuWire {
            index,
            label: label.to_string(),
            gpu_c: die,
            mem_temp_c: mem,
            ..GpuWire::default()
        }
    }

    fn labels(entries: &[TempEntry]) -> Vec<&str> {
        entries.iter().map(|entry| entry.label.as_str()).collect()
    }

    #[test]
    fn cpu_sensors_map_to_crisp_labels() {
        let snap = snapshot(
            Vec::new(),
            vec![
                temp("k10temp", "Tctl", 670),
                temp("k10temp", "Tdie", 450),
                temp("k10temp", "Tccd1", 415),
                temp("zenpower", "Tccd2", 423),
                temp("coretemp", "Package id 0", 470),
                temp("coretemp", "Package id 1", 480),
                temp("k10temp", "Core 3", 420),
                temp("k10temp", "temp2", 400),
            ],
            Host::default(),
        );
        let entries = collect_all_temps(&snap);
        assert_eq!(
            labels(&entries),
            ["Tctl", "Tdie", "CCD1", "CCD2", "CPU", "PKG1", "C3", "T2"]
        );
        // CPU strain is 48..82 °C.
        assert!((entries[0].strain_pct - 55.88).abs() < 0.1);
        assert!(!entries[0].show_tenths);
    }

    #[test]
    fn coolant_chips_are_cool_with_tenths() {
        for chip in ["z53", "kraken_x62", "aquacomputer", "corsaircpro_h150i"] {
            let snap = snapshot(
                Vec::new(),
                vec![temp(chip, "Coolant temp", 331)],
                Host::default(),
            );
            let entries = collect_all_temps(&snap);
            assert_eq!(entries[0].label, "COOL", "{chip}");
            assert!(entries[0].show_tenths, "{chip}");
            assert_eq!(entries[0].celsius, 33.1);
            // Coolant strain is 27..38 °C.
            assert!((entries[0].strain_pct - 55.45).abs() < 0.1, "{chip}");
        }
    }

    #[test]
    fn nvme_drives_get_stable_indices_and_sensor_names() {
        let snap = snapshot(
            Vec::new(),
            vec![
                temp("nvme-863e", "Composite", 449),
                temp("nvme-863e", "Sensor 1", 449),
                temp("nvme-863e", "Sensor 2", 569),
                temp("nvme-145h", "Composite", 460),
                temp("nvme-145h", "Sensor 1", 470),
                temp("nvme-145h", "temp3", 480),
            ],
            Host::default(),
        );
        let entries = collect_all_temps(&snap);
        assert_eq!(
            labels(&entries),
            ["NV0", "NV0s1", "NV0s2", "NV1", "NV1s1", "NV1:T3"]
        );
        // NVMe strain is 40..65 °C.
        assert!((entries[2].strain_pct - 67.6).abs() < 0.1);
    }

    #[test]
    fn board_sensors_cover_systin_cputin_aux_and_vrm() {
        let snap = snapshot(
            Vec::new(),
            vec![
                temp("nct6798", "SYSTIN", 430),
                temp("nct6798", "CPUTIN", 370),
                temp("nct6798", "AUXTIN0", 260),
                temp("nct6798", "AUXTIN1", 580),
                temp("nct6798", "AUXTIN2", 140),
                temp("nct6798", "AUXTIN3", 260),
                temp("nct6798", "AUXTIN4", 430),
                temp("it8728", "temp1", 380),
                temp("w83627", "temp2", 390),
            ],
            Host::default(),
        );
        let entries = collect_all_temps(&snap);
        assert_eq!(
            labels(&entries),
            [
                "SYS", "CPUTIN", "AUX0", "VRM", "AUX2", "AUX3", "AUX4", "T1", "T2"
            ]
        );
    }

    #[test]
    fn every_nic_keeps_its_own_label() {
        let snap = snapshot(
            Vec::new(),
            vec![
                temp("r8169_0_700_00", "temp1", 520),
                temp("igc_0", "temp1", 540),
                temp("igb_0", "temp2", 500),
                temp("ixgbe_0", "temp1", 490),
                temp("mlx5_0", "temp1", 470),
                temp("iwlwifi_1", "temp1", 450),
            ],
            Host::default(),
        );
        let entries = collect_all_temps(&snap);
        assert_eq!(
            labels(&entries),
            ["NIC", "NIC2", "NIC3", "NIC4", "NIC5", "NIC6"]
        );
    }

    #[test]
    fn generic_chips_use_short_names_and_compact_pairs() {
        let snap = snapshot(
            Vec::new(),
            vec![
                temp("amdgpu", "temp1", 550),
                temp("acpitz", "temp1", 300),
                temp("pch_cannonlake", "temp1", 420),
                temp("amdgpu", "edge", 610),
                temp("thinkpad", "Thinkpad", 450),
            ],
            Host::default(),
        );
        let entries = collect_all_temps(&snap);
        assert_eq!(
            labels(&entries),
            ["amdgpu", "acpitz", "pch_cann", "amdgpu:e", "thinkpad"]
        );
        for entry in &entries {
            assert!(entry.label.chars().count() <= MAX_LABEL_CHARS);
        }
    }

    #[test]
    fn multi_gpu_die_and_memory_are_all_kept() {
        let snap = snapshot(
            vec![
                gpu(0, "V100", Some(42.0), Some(40.0)),
                gpu(1, "", Some(76.0), Some(84.0)),
            ],
            Vec::new(),
            Host::default(),
        );
        let entries = collect_all_temps(&snap);
        assert_eq!(labels(&entries), ["V100", "V100M", "GPU1", "GPU1M"]);
        // Die 35..70, memory junction 45..90.
        assert!((entries[0].strain_pct - 20.0).abs() < 0.1);
        assert!((entries[1].strain_pct - 0.0).abs() < 0.1);
        assert!((entries[3].strain_pct - (84.0 - 45.0) / 45.0 * 100.0).abs() < 0.1);
    }

    #[test]
    fn long_gpu_labels_are_compacted_but_keep_their_suffix() {
        let snap = snapshot(
            vec![gpu(3, "A very long device label", Some(50.0), Some(60.0))],
            Vec::new(),
            Host::default(),
        );
        let entries = collect_all_temps(&snap);
        assert_eq!(entries.len(), 2);
        assert!(entries[0].label.chars().count() <= MAX_LABEL_CHARS);
        assert!(entries[1].label.ends_with('M'));
        assert!(entries[1].label.chars().count() <= MAX_LABEL_CHARS);
    }

    #[test]
    fn a_gpu_label_is_used_as_given() {
        let snap = snapshot(
            vec![gpu(0, "V100", Some(42.0), Some(40.0))],
            Vec::new(),
            Host::default(),
        );
        let entries = collect_all_temps(&snap);
        assert_eq!(labels(&entries), ["V100", "V100M"]);
    }

    #[test]
    fn legacy_gpu_row_is_not_duplicated_when_gpus_report() {
        let snap = snapshot(
            vec![gpu(0, "V100", Some(41.0), None)],
            vec![temp("gpu", "gpu", 410), temp("k10temp", "Tctl", 466)],
            Host::default(),
        );
        let entries = collect_all_temps(&snap);
        assert_eq!(labels(&entries), ["V100", "Tctl"]);
    }

    #[test]
    fn an_empty_gpu_list_falls_back_to_the_host_reading() {
        let host = Host {
            gpu_c: Some(41.0),
            ..Host::default()
        };
        let snap = snapshot(Vec::new(), vec![temp("k10temp", "Tctl", 466)], host);
        let entries = collect_all_temps(&snap);
        assert_eq!(entries[0].label, "GPU");
        assert_eq!(entries[0].celsius, 41.0);
        // Die strain is 35..70 °C.
        assert!((entries[0].strain_pct - 17.14).abs() < 0.1);
    }

    #[test]
    fn a_legacy_gpu_row_folds_into_the_host_fallback() {
        let host = Host {
            gpu_c: Some(41.0),
            ..Host::default()
        };
        let snap = snapshot(Vec::new(), vec![temp("gpu", "gpu", 390)], host);
        let entries = collect_all_temps(&snap);
        assert_eq!(labels(&entries), ["GPU"]);
        assert_eq!(entries[0].celsius, 41.0);
    }

    #[test]
    fn empty_temps_fall_back_to_host_cpu_and_coolant() {
        let host = Host {
            cpu_c: Some(46.75),
            coolant_c: Some(33.1),
            ..Host::default()
        };
        let snap = snapshot(Vec::new(), Vec::new(), host);
        let entries = collect_all_temps(&snap);
        assert_eq!(labels(&entries), ["CPU", "COOL"]);
        assert!(entries[1].show_tenths);
        assert!((entries[1].strain_pct - 55.45).abs() < 0.1);
    }

    #[test]
    fn empty_temps_with_gpus_still_adds_the_host_fallbacks() {
        let host = Host {
            cpu_c: Some(50.0),
            coolant_c: Some(30.0),
            ..Host::default()
        };
        let snap = snapshot(vec![gpu(0, "3090", Some(70.0), None)], Vec::new(), host);
        let entries = collect_all_temps(&snap);
        assert_eq!(labels(&entries), ["3090", "CPU", "COOL"]);
    }

    #[test]
    fn strain_is_clamped_to_zero_and_one_hundred_twenty_five() {
        let snap = snapshot(
            Vec::new(),
            vec![
                temp("z53", "Coolant temp", -200),
                temp("k10temp", "Tctl", 1500),
            ],
            Host::default(),
        );
        let entries = collect_all_temps(&snap);
        assert_eq!(entries[0].strain_pct, 0.0);
        assert_eq!(entries[1].strain_pct, 125.0);
    }

    #[test]
    fn every_label_is_short_and_printable() {
        let snap = snapshot(
            vec![gpu(0, "A very long device label", Some(50.0), Some(60.0))],
            vec![
                temp("k10temp", "Package id 12", 400),
                temp("nvme-abc", "Sensor 123456789", 400),
                temp("some_very_long_chip_name", "sensor name", 400),
                temp("nct6798", "AUXTIN123", 400),
            ],
            Host::default(),
        );
        for entry in collect_all_temps(&snap) {
            assert!(
                entry.label.chars().count() <= MAX_LABEL_CHARS,
                "{:?} is too long",
                entry.label
            );
            assert!(entry.label.chars().all(|ch| ch.is_ascii_graphic()));
            assert!(entry.strain_pct >= 0.0 && entry.strain_pct <= 125.0);
        }
    }

    #[test]
    fn no_data_is_an_empty_list() {
        let snap = snapshot(Vec::new(), Vec::new(), Host::default());
        assert!(collect_all_temps(&snap).is_empty());
    }

    #[test]
    fn unicode_labels_straddling_prefix_boundaries_do_not_panic() {
        let snap = snapshot(
            Vec::new(),
            vec![
                temp("k10temp", "abcé", 500),
                temp("nvme-1", "Sensör 1", 450),
                temp("nct6798", "AUXTÏN1", 600),
                temp("custom", "tem\u{00e9}1", 400),
            ],
            Host::default(),
        );
        let entries = collect_all_temps(&snap);
        assert_eq!(entries.len(), 4);
        for entry in entries {
            assert!(entry.label.chars().count() <= MAX_LABEL_CHARS);
        }
    }
}
