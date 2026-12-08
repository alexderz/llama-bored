//! The dash source (v0.10): CLI resolution, bounded reading, the native
//! five-zone renderer at every pane size, and the binary's `--once` path.
//!
//! Fixtures are built here from `llama_core` types: the public repo carries
//! no captured hostnames or live telemetry.

use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use llama_core::backend::Backend;
use llama_core::dash::{
    self, DASH_SCHEMA, DashLane, DashRecentRow, DashSlot, DashSpeed, DashState, DashTimelinePoint,
    DashYield,
};
use llama_core::wire::{
    self, Ai, AiWire, CountersWire, FanRowWire, GpuWire, Host, ModelState, ModelWire, SourceWire,
    Sources, TempWire, Tokens, WireSnapshot,
};
use llama_view::{
    CliError, Options, SourceKind, now_unix_ms, parse_args, read_bounded, read_dash,
    read_dash_from, read_snapshot, read_snapshot_from, render_dash, snapshot_stale_secs,
};

fn no_env(_: &str) -> Option<String> {
    None
}

fn parse(args: &[&str]) -> Result<Options, CliError> {
    parse_args(std::iter::once("llama-view").chain(args.iter().copied()))
}

fn env_of(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
    let pairs: Vec<(String, String)> = pairs
        .iter()
        .map(|(key, value)| ((*key).to_string(), (*value).to_string()))
        .collect();
    move |key| {
        pairs
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.clone())
    }
}

// ---------------------------------------------------------------------------
// Fixtures

fn snapshot() -> WireSnapshot {
    WireSnapshot {
        schema: wire::SCHEMA,
        run_id: 1,
        seq: 42,
        t_mono_ns: 1,
        t_wall_ms: now_unix_ms(),
        host: Host {
            load_pct: Some(12.0),
            activity_pct: Some(20.0),
            cpu_pct: Some(9.0),
            cpu_topk_pct: Some(12.0),
            gpu_pct: Some(55.0),
            mem_pct: Some(41.0),
            coolant_c: Some(31.2),
            cpu_c: Some(44.0),
            gpu_c: Some(52.0),
            gpu_w: Some(153.0),
            gpu_limit_w: Some(400.0),
            thermal_pct: Some(38.2),
            thermal_source: Some("GPU0 52C".to_string()),
            hottest_c: Some(52.0),
            effort_pct: Some(4.0),
            effort_source: Some("3090 SM".to_string()),
            io_psi_pct: Some(1.2),
            net_rx_bps: Some(3147.0),
            net_tx_bps: Some(2798.0),
            ..Host::default()
        },
        gpus: vec![
            gpu(0, "V100", "V100", 0.0, 16 << 30),
            gpu(1, "3090", "3090", 95.0, 22 << 30),
        ],
        ai: Ai {
            state: AiWire::Loaded,
            models: vec![ModelWire {
                name: "demo-8b".to_string(),
                state: ModelState::Ready,
                id: Some("demo-8b".to_string()),
                version: None,
                full_name: None,
                detail: None,
                backend: Some(Backend::LlamaCpp),
                running: Some(1),
                queued: Some(0),
                kv_fill: Some(0.42),
                slots_total: Some(2),
                max_running: Some(1),
                inflight: None,
                prompt_tokens: Some(1000),
                prompt_cached_tokens: Some(800),
                slot_ctx: Vec::new(),
                engine: None,
                counters: Some(CountersWire {
                    gen_tokens: Some(100),
                    ..CountersWire::default()
                }),
                kv: None,
            }],
        },
        tokens: Tokens {
            decoded_total: Some(1000),
            prompt_total: Some(5000),
        },
        fans: Vec::new(),
        fan_rows: vec![FanRowWire {
            chip: "nct6798".to_string(),
            channel: 1,
            label: "fan1".to_string(),
            rpm: Some(1119),
            pwm: Some(98),
        }],
        temps: vec![
            TempWire {
                chip: "k10temp".to_string(),
                sensor: "Tctl".to_string(),
                tenths: 450,
            },
            TempWire {
                chip: "k10temp".to_string(),
                sensor: "Tccd1".to_string(),
                tenths: 410,
            },
            TempWire {
                chip: "k10temp".to_string(),
                sensor: "Tccd2".to_string(),
                tenths: 420,
            },
            TempWire {
                chip: "z53".to_string(),
                sensor: "Coolant temp".to_string(),
                tenths: 312,
            },
            TempWire {
                chip: "nvme-1".to_string(),
                sensor: "Composite".to_string(),
                tenths: 470,
            },
            TempWire {
                chip: "nvme-1".to_string(),
                sensor: "Sensor 1".to_string(),
                tenths: 480,
            },
            TempWire {
                chip: "nvme-1".to_string(),
                sensor: "Sensor 2".to_string(),
                tenths: 490,
            },
            TempWire {
                chip: "nct6798".to_string(),
                sensor: "SYSTIN".to_string(),
                tenths: 430,
            },
            TempWire {
                chip: "nct6798".to_string(),
                sensor: "CPUTIN".to_string(),
                tenths: 370,
            },
            TempWire {
                chip: "nct6798".to_string(),
                sensor: "AUXTIN0".to_string(),
                tenths: 260,
            },
            TempWire {
                chip: "nct6798".to_string(),
                sensor: "AUXTIN1".to_string(),
                tenths: 380,
            },
            TempWire {
                chip: "nct6798".to_string(),
                sensor: "AUXTIN2".to_string(),
                tenths: 140,
            },
            TempWire {
                chip: "nct6798".to_string(),
                sensor: "AUXTIN3".to_string(),
                tenths: 260,
            },
            TempWire {
                chip: "nct6798".to_string(),
                sensor: "AUXTIN4".to_string(),
                tenths: 430,
            },
            TempWire {
                chip: "r8169".to_string(),
                sensor: "temp1".to_string(),
                tenths: 480,
            },
        ],
        sources: Some(Sources {
            llama_swap: Some(SourceWire {
                up: true,
                latency_s: Some(0.001),
            }),
            gpu: Some(SourceWire {
                up: true,
                latency_s: None,
            }),
            ..Sources::default()
        }),
        suspected_loads: Vec::new(),
    }
}

fn gpu(index: u32, label: &str, name: &str, pct: f32, used: u64) -> GpuWire {
    GpuWire {
        index,
        uuid: format!("GPU-{index}"),
        pci: format!("0000:0{index}:00.0"),
        label: label.to_string(),
        name: name.to_string(),
        gpu_pct: Some(pct),
        mem_util_pct: Some(pct / 2.0),
        gpu_c: Some(52.0),
        mem_temp_c: (index == 0).then_some(40.0),
        gpu_w: Some(if index == 0 { 23.0 } else { 130.0 }),
        gpu_limit_w: Some(if index == 0 { 250.0 } else { 150.0 }),
        vram_used_bytes: Some(used),
        vram_total_bytes: Some(24 << 30),
        sm_mhz: Some(1500),
        mem_mhz: Some(9000),
        fan_pct: Some(40),
        ..GpuWire::default()
    }
}

fn dash_state() -> DashState {
    DashState {
        schema: DASH_SCHEMA,
        run_id: 1,
        seq: 43,
        t_mono_ns: 2,
        t_wall_ms: now_unix_ms(),
        uptime_s: 3660,
        host_name: "NODE".to_string(),
        clock: "2026-12-07 00:00:00".to_string(),
        state: "crunching".to_string(),
        speed: DashSpeed {
            write_tps: Some(120.0),
            write_src: "last".to_string(),
            write_ceiling: 250.0,
            read_tps: Some(4800.0),
            read_src: "last".to_string(),
            read_ceiling: 1500.0,
            running: 1,
            queued: 0,
            prefilling: 0,
            ttft_ms: Some(120.0),
            itl_p50_ms: Some(14.0),
            itl_max_ms: Some(30.0),
            spec_summary: "demo spec 77%".to_string(),
            ctx_scanned_tps: Some(1200.0),
        },
        yield_stats: DashYield {
            out_tok_per_j: Some(2.5),
            all_tok_per_j: Some(900.0),
            wh_per_m_out: Some(1.0),
            cache_hit_pct: Some(98.0),
            cache_reuse_x: Some(63.0),
            roofline: "normal".to_string(),
            session_out_tokens: 100,
            session_prompt_tokens: 1000,
            session_cached_tokens: 800,
            session_energy_wh: 1.5,
            session_req_ok: 3,
            session_req_err: 0,
        },
        lanes: vec![DashLane {
            id: "demo-8b".to_string(),
            name: "demo-8b · standard".to_string(),
            engine: "llama.cpp".to_string(),
            active: true,
            gpu_tag: "GPU0 3090".to_string(),
            vram_gb: Some(22.7),
            specs: "ctx 32k kv int8 spec 77%".to_string(),
            running: 1,
            queued: 0,
            kv_pct: Some(42.0),
            rate_text: "120 t/s 98% hit".to_string(),
            slots: vec![DashSlot {
                id: "s0".to_string(),
                phase: "DECODE".to_string(),
                cached_pct: 60,
                new_pct: 20,
                out_pct: 20,
                ctx_text: "8k/32k".to_string(),
                rate_text: "120".to_string(),
                beats: 12,
            }],
            cadence: Vec::new(),
        }],
        timeline: (0..120)
            .map(|i| DashTimelinePoint {
                write_tps: ((i % 20) as f32) * 6.0,
                read_tps: ((i % 11) as f32) * 120.0,
                thermal_pct: 30.0 + ((i % 15) as f32),
                yield_tok_j: 2.0 + ((i % 7) as f32) * 0.1,
            })
            .collect(),
        recent: vec![
            recent_row(3, "OK", 1000, 800, 200, 120),
            recent_row(2, "OK", 900, 700, 200, 90),
            recent_row(1, "ERR", 0, 0, 0, 0),
        ],
        health_errors: 0,
    }
}

fn recent_row(
    id: u32,
    state: &str,
    prompt: u64,
    cached: u64,
    new: u64,
    output: u64,
) -> DashRecentRow {
    DashRecentRow {
        id,
        time: "00:00:00".to_string(),
        model: "demo-8b".to_string(),
        live: false,
        state: state.to_string(),
        prompt_tok: prompt,
        cached_tok: cached,
        cached_unknown: false,
        new_tok: new,
        output_tok: output,
        write_tps: Some(120.0),
        write_approx: false,
        yield_tok_j: Some(2.5),
        dur: "2.4s".to_string(),
        err: state == "ERR",
    }
}

// ---------------------------------------------------------------------------
// CLI

#[test]
fn cli_default_is_dash_and_flags_resolve_in_order() {
    let opts = parse(&[]).expect("defaults");
    assert_eq!(opts.source, None);
    assert!(!opts.vt_explicit);
    assert_eq!(source(opts.clone(), no_env), Some(SourceKind::Dash));

    for (args, want) in [
        (&["--source", "dash"][..], SourceKind::Dash),
        (&["--source", "vcsa"][..], SourceKind::Vcsa),
        (&["--source", "grid"][..], SourceKind::Grid),
        (&["--snapshot", "/tmp/s.json"][..], SourceKind::Dash),
        (&["--dash", "/tmp/d.json"][..], SourceKind::Dash),
        (&["--grid", "/tmp/grid"][..], SourceKind::Grid),
        (&["--device", "/tmp/vcsa1"][..], SourceKind::Vcsa),
        (&["--vt", "3"][..], SourceKind::Vcsa),
    ] {
        let opts = parse(args).unwrap_or_else(|err| panic!("{}: {err:?}", args.join(" ")));
        assert_eq!(source(opts, no_env), Some(want), "{args:?}");
    }
    assert!(parse(&["--vt", "3"]).expect("vt").vt_explicit);
}

fn source(opts: Options, env: impl Fn(&str) -> Option<String>) -> Option<SourceKind> {
    llama_view::source_kind(&opts, env).ok()
}

#[test]
fn env_selects_a_source_and_flags_beat_it() {
    let opts = parse(&[]).expect("defaults");
    for (value, want) in [
        ("dash", SourceKind::Dash),
        ("grid", SourceKind::Grid),
        ("vcsa", SourceKind::Vcsa),
    ] {
        assert_eq!(
            source(opts.clone(), env_of(&[("LLAMA_VIEW_SOURCE", value)])),
            Some(want),
            "{value}"
        );
    }
    let flagged = parse(&["--source", "vcsa"]).expect("flag");
    assert_eq!(
        source(flagged, env_of(&[("LLAMA_VIEW_SOURCE", "grid")])),
        Some(SourceKind::Vcsa)
    );
    let dashed = parse(&[]).expect("defaults");
    assert!(
        matches!(
            llama_view::source_kind(&dashed, env_of(&[("LLAMA_VIEW_SOURCE", "tty")])),
            Err(CliError::Message(message)) if message.contains("LLAMA_VIEW_SOURCE")
        ),
        "an unknown env value is an error"
    );
}

#[test]
fn snapshot_and_dash_conflict_with_vcsa_grid_and_each_other() {
    for args in [
        &["--snapshot", "/tmp/s", "--source", "vcsa"][..],
        &["--snapshot", "/tmp/s", "--source", "grid"][..],
        &["--dash", "/tmp/d", "--source", "vcsa"][..],
        &["--dash", "/tmp/d", "--source", "grid"][..],
        &["--snapshot", "/tmp/s", "--grid", "/tmp/g"][..],
        &["--dash", "/tmp/d", "--grid", "/tmp/g"][..],
        &["--snapshot"][..],
        &["--dash"][..],
        &["--source", "tty"][..],
    ] {
        assert!(
            matches!(parse(args), Err(CliError::Message(_))),
            "{args:?} should be refused"
        );
    }
    // The dash flags together are fine; the later one wins per field.
    let both = parse(&["--snapshot", "/tmp/s", "--dash", "/tmp/d"]).expect("both");
    assert_eq!(both.snapshot, Some(PathBuf::from("/tmp/s")));
    assert_eq!(both.dash, Some(PathBuf::from("/tmp/d")));
}

#[test]
fn grid_refuses_every_source_but_grid_and_names_it() {
    for source in ["dash", "vcsa"] {
        let args = ["--grid", "/tmp/g", "--source", source];
        match parse(&args) {
            Err(CliError::Message(message)) => {
                assert!(
                    message.contains("--grid needs --source grid"),
                    "{args:?}: {message}"
                );
                assert!(message.contains(source), "{args:?}: {message}");
            }
            other => panic!("{args:?} should be refused, got {other:?}"),
        }
    }
    assert!(
        parse(&["--grid", "/tmp/g", "--source", "grid"]).is_ok(),
        "--source grid is the one match"
    );
    assert!(
        parse(&["--grid", "/tmp/g"]).is_ok(),
        "no --source implies grid"
    );
}

#[test]
fn console_flags_conflict_with_snapshot_and_dash() {
    for (args, named) in [
        (&["--vt", "3", "--snapshot", "/tmp/s"][..], "--vt"),
        (&["--vt", "3", "--dash", "/tmp/d"][..], "--vt"),
        (
            &["--device", "/tmp/vcsa3", "--snapshot", "/tmp/s"][..],
            "--device",
        ),
        (
            &["--device", "/tmp/vcsa3", "--dash", "/tmp/d"][..],
            "--device",
        ),
    ] {
        match parse(args) {
            Err(CliError::Message(message)) => {
                assert!(
                    message.contains("cannot be combined with"),
                    "{args:?}: {message}"
                );
                assert!(message.contains(named), "{args:?}: {message}");
            }
            other => panic!("{args:?} should be refused, got {other:?}"),
        }
    }
    // `--vt` is only a conflict when it was asked for: the default is not.
    assert!(parse(&["--snapshot", "/tmp/s"]).is_ok());
    assert!(parse(&["--vt", "11", "--device", "/tmp/vcsa11"]).is_ok());
}

#[test]
fn help_names_the_dash_default_and_both_paths() {
    let help = llama_view::HELP;
    for needle in [
        "dash (default)",
        "--snapshot",
        "--dash",
        "SPEED",
        "EFFORT",
        "TEMPS",
        "TIMELINE",
        "RECENT",
    ] {
        assert!(help.contains(needle), "{needle}");
    }
}

// ---------------------------------------------------------------------------
// Bounded reader

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("dash-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn write_snapshot(path: &Path) {
    std::fs::write(path, wire::to_json(&snapshot()).expect("encode")).expect("write snapshot");
}

fn write_dash(path: &Path) {
    std::fs::write(path, dash::to_json(&dash_state()).expect("encode")).expect("write dash");
}

#[test]
fn bounded_reader_takes_a_valid_snapshot_and_dash() {
    let dir = scratch("valid");
    let snap_path = dir.join("snapshot.json");
    let dash_path = dir.join("dash.json");
    write_snapshot(&snap_path);
    write_dash(&dash_path);

    let snap = read_snapshot(Some(&snap_path)).expect("valid snapshot");
    assert_eq!(snap.seq, 42);
    let state = read_dash(Some(&dash_path)).expect("valid dash");
    assert_eq!(state.seq, 43);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bounded_reader_refuses_symlinks_directories_and_oversize() {
    let dir = scratch("refuse");
    let real = dir.join("real.json");
    write_snapshot(&real);
    let link = dir.join("link.json");
    symlink(&real, &link).expect("symlink");
    assert!(read_snapshot(Some(&link)).is_err(), "symlink refused");

    let folder = dir.join("folder.json");
    std::fs::create_dir(&folder).expect("dir");
    assert!(read_snapshot(Some(&folder)).is_err(), "directory refused");

    let big = dir.join("big.json");
    std::fs::write(&big, vec![b' '; wire::MAX_BYTES + 1]).expect("big");
    assert!(read_snapshot(Some(&big)).is_err(), "oversize refused");
    assert!(read_bounded(&big, 16).is_err(), "small cap refused");

    let missing = dir.join("missing.json");
    assert!(read_snapshot(Some(&missing)).is_err(), "missing refused");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn default_search_falls_back_from_grid_to_watch() {
    let dir = scratch("fallback");
    let grid = dir.join("grid.json");
    let watch = dir.join("watch.json");
    write_snapshot(&watch);
    let snap = read_snapshot_from(&[&grid, &watch]).expect("watch fallback");
    assert_eq!(snap.seq, 42);

    std::fs::write(&grid, b"not json").expect("bad grid");
    let snap = read_snapshot_from(&[&grid, &watch]).expect("invalid grid falls back");
    assert_eq!(snap.seq, 42);
    assert!(
        read_snapshot_from(&[&grid]).is_err(),
        "explicit list has no fallback"
    );
    let absent = dir.join("absent-watch.json");
    assert!(read_snapshot_from(&[&grid, &absent]).is_err());

    let dash_grid = dir.join("grid-dash.json");
    let dash_watch = dir.join("watch-dash.json");
    write_dash(&dash_watch);
    let state = read_dash_from(&[&dash_grid, &dash_watch]).expect("dash fallback");
    assert_eq!(state.seq, 43);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn staleness_is_five_seconds_and_never_for_the_future() {
    let mut snap = snapshot();
    snap.t_wall_ms = 10_000;
    assert_eq!(snapshot_stale_secs(&snap, 10_000), None);
    assert_eq!(snapshot_stale_secs(&snap, 15_000), None);
    assert_eq!(snapshot_stale_secs(&snap, 15_001), Some(5));
    assert_eq!(snapshot_stale_secs(&snap, 5_000), None, "clock skew");
}

// ---------------------------------------------------------------------------
// Layout

const ALLOWED_EXTRA: &[char] = &[
    '·', '…', '≈', '°', '–', '—', '•', '’', '‘', '“', '”', '█', '▓', '▒', '░', '▌', '▐', '▀', '▄',
    '▁', '▂', '▃', '▅', '▆', '▇', '▏', '▕', '╭', '╮', '╰', '╯', '│', '─', '├', '┤', '┬', '┴', '┼',
];

fn assert_cells(cols: u16, rows: u16, text: &str) {
    assert_eq!(text.chars().count(), usize::from(cols) * usize::from(rows));
    for ch in text.chars() {
        assert!(!ch.is_control(), "control character {ch:?}");
        assert!(
            ch.is_ascii() || ALLOWED_EXTRA.contains(&ch),
            "non-width-1 glyph {ch:?}"
        );
        let cp = ch as u32;
        assert!(
            !(0x1F300..=0x1FAFF).contains(&cp) && !(0x1100..=0x115F).contains(&cp),
            "wide/emoji character {ch:?}"
        );
    }
}

fn layout(cols: u16, rows: u16, snap: Option<&WireSnapshot>, dash: Option<&DashState>) -> String {
    let screen = render_dash((cols, rows), snap, dash);
    assert_eq!((screen.cols, screen.rows), (cols, rows));
    assert_eq!(screen.cells.len(), usize::from(cols) * usize::from(rows));
    let text: String = screen.cells.iter().map(|cell| cell.ch).collect();
    assert_cells(cols, rows, &text);
    text
}

fn rows_of(text: &str, cols: u16) -> Vec<Vec<char>> {
    text.chars()
        .collect::<Vec<char>>()
        .chunks(usize::from(cols))
        .map(|row| row.to_vec())
        .collect()
}

/// Every `╭…╮` corner has `│` down both columns until its `╰…╯`, at any
/// width: a value that runs into a border would break its own card here.
fn assert_card_borders(rows: &[Vec<char>], cols: usize, pane: &str) {
    for (y, row) in rows.iter().enumerate() {
        for (x, ch) in row.iter().enumerate() {
            if *ch != '╭' {
                continue;
            }
            let right = (x..cols)
                .find(|&col| row[col] == '╮')
                .unwrap_or_else(|| panic!("{pane}: unpaired ╭ at row {y} col {x}"));
            let bottom = (y + 1..rows.len())
                .find(|&probe| rows[probe][x] == '╰')
                .unwrap_or_else(|| panic!("{pane}: unterminated card at col {x}"));
            assert_eq!(rows[bottom][right], '╯', "{pane}: card {x}..{right}");
            for (probe, line) in rows.iter().enumerate().take(bottom).skip(y + 1) {
                assert_eq!(
                    line[x],
                    '│',
                    "{pane}: left border at col {x} broken on row {probe}: {:?}",
                    line.iter().collect::<String>()
                );
                assert_eq!(
                    line[right],
                    '│',
                    "{pane}: right border at col {right} broken on row {probe}: {:?}",
                    line.iter().collect::<String>()
                );
            }
        }
    }
}

/// A label printed by a pillar must start its own cell: a value that ran into
/// it leaves a digit or a unit right before the label.
fn assert_labels_own_their_cell(
    rows: &[Vec<char>],
    band: std::ops::RangeInclusive<usize>,
    pane: &str,
) {
    const LABELS: [&str; 7] = [
        "WRITE", "READ", "STREAMS", "TTFT", "THERMAL", "LOAD", "CACHE",
    ];
    for y in band {
        let line: String = rows[y].iter().collect();
        for label in LABELS {
            let mut from = 0;
            while let Some(offset) = line[from..].find(label) {
                let at = from + offset;
                let before = line[..at].chars().next_back();
                assert!(
                    matches!(before, None | Some(' ') | Some('│')),
                    "{pane}: {label} at row {y} col {at} is collided with: {line:?}"
                );
                from = at + label.len();
            }
        }
    }
}

#[test]
fn pillar_values_never_touch_a_label_or_a_border() {
    let snap = snapshot();
    let mut hot = dash_state();
    hot.speed.write_tps = Some(999.9);
    hot.speed.read_tps = Some(123_456.0);
    hot.speed.ttft_ms = Some(12_345.0);
    hot.yield_stats.out_tok_per_j = Some(123.4);
    hot.yield_stats.cache_hit_pct = Some(100.0);
    let mut sizes: Vec<(u16, u16)> = (60..=80).map(|cols| (cols, 24)).collect();
    sizes.push((60, 16));
    for (cols, pane_rows) in sizes {
        for dash in [dash_state(), hot.clone()] {
            let text = layout(cols, pane_rows, Some(&snap), Some(&dash));
            let rows = rows_of(&text, cols);
            let pane = format!("{cols}x{pane_rows} write {:?}", dash.speed.write_tps);
            assert_card_borders(&rows, usize::from(cols), &pane);
            // The pillars are the two content rows of the hero band.
            assert_labels_own_their_cell(&rows, 1..=4, &pane);
            let hero: String = rows[1..=4].concat().iter().collect();
            for label in ["WRITE", "READ", "THERMAL", "LOAD", "CACHE"] {
                assert!(
                    hero.contains(label),
                    "{pane}: {label} missing from {hero:?}"
                );
            }
            assert!(
                hero.contains("120") || hero.contains("1000") || hero.contains("10…"),
                "{pane}: WRITE value missing: {hero:?}"
            );
        }
    }
}

#[test]
fn temps_lists_every_sensor_and_effort_keeps_its_callout() {
    let snap = snapshot();
    let dash = dash_state();
    let text = layout(160, 44, Some(&snap), Some(&dash));
    assert!(text.contains("TEMPS"), "TEMPS card missing");
    for needle in [
        "Tctl", "CCD1", "CCD2", "COOL", "NV0", "NV0s1", "NV0s2", "SYS", "CPUTIN", "VRM", "AUX0",
        "AUX2", "AUX3", "AUX4", "NIC", "V100", "V100M", "3090",
    ] {
        assert!(text.contains(needle), "{needle} missing");
    }
    assert!(
        text.contains("18 · max"),
        "sensor count / peak note missing: {text:?}"
    );
    assert!(text.contains("LED: THERMAL"), "EFFORT legend missing");
    assert!(text.contains("POWER"), "EFFORT power line missing");
    assert!(!text.contains("TOK/J"), "TOK/J must be gone");
    assert!(!text.contains("t/J"), "t/J must be gone");
    assert!(!text.contains("YIELD"), "YIELD must be gone");
}

#[test]
fn timeline_sits_above_recent_above_the_footer() {
    let snap = snapshot();
    let dash = dash_state();
    let text = layout(160, 44, Some(&snap), Some(&dash));
    let timeline = text.find("TIMELINE").expect("timeline");
    let recent = text.find("RECENT").expect("recent");
    assert!(timeline < recent, "TIMELINE must come before RECENT");
    let footer = text.rfind("LED ").expect("footer");
    assert!(recent < footer);
}

#[test]
fn the_heat_readout_keeps_a_space_after_its_label() {
    let snap = snapshot();
    let dash = dash_state();
    let text = layout(80, 24, Some(&snap), Some(&dash));
    assert!(
        text.contains("HEAT █") || text.contains("HEAT ░"),
        "{text:?}"
    );
    assert!(!text.contains("HEAT█"), "HEAT must not touch its bar");
}

#[test]
fn a_gpu_label_that_already_names_itself_is_not_prefixed_twice() {
    let mut snap = snapshot();
    snap.gpus[0].label = "GPU0 V100".to_string();
    let dash = dash_state();
    let text = layout(160, 44, Some(&snap), Some(&dash));
    assert!(text.contains("GPU0 V100"), "a prefixed label is kept as-is");
    assert!(!text.contains("GPU0 GPU0"), "{text:?}");
    // A label without the prefix still names its index.
    assert!(text.contains("GPU1 3090"), "{text:?}");
}

#[test]
fn every_zone_renders_at_200x55() {
    let snap = snapshot();
    let dash = dash_state();
    let text = layout(200, 55, Some(&snap), Some(&dash));
    for header in [
        "SPEED", "EFFORT", "TEMPS", "MODELS", "HARDWARE", "TIMELINE", "RECENT",
    ] {
        assert!(text.contains(header), "{header} missing");
    }
    for word in ["WRITE", "READ", "HEAT", "CACHE", "SESSION", "FANS"] {
        assert!(text.contains(word), "{word} missing");
    }
    assert_eq!(
        text.matches("╭").count(),
        text.matches("╮").count(),
        "rounded corners pair"
    );
}

#[test]
fn every_zone_renders_at_140x42_and_100x30() {
    for (cols, rows) in [(140u16, 42u16), (100u16, 30u16)] {
        let snap = snapshot();
        let dash = dash_state();
        let text = layout(cols, rows, Some(&snap), Some(&dash));
        for header in [
            "SPEED", "EFFORT", "TEMPS", "MODELS", "HARDWARE", "TIMELINE", "RECENT",
        ] {
            assert!(text.contains(header), "{cols}x{rows}: {header} missing");
        }
    }
}

#[test]
fn narrow_and_stacked_panes_drop_zones_cleanly() {
    let snap = snapshot();
    let dash = dash_state();
    let text = layout(80, 24, Some(&snap), Some(&dash));
    for header in ["SPEED", "EFFORT", "TEMPS", "MODELS", "HARDWARE", "RECENT"] {
        assert!(text.contains(header), "{header} missing");
    }
    assert!(!text.contains("TIMELINE"), "no timeline below 28 rows");
    // Stacked at 80 columns: MODELS above HARDWARE, not side by side.
    let model_at = text.find("MODELS").expect("models");
    let hardware_at = text.find("HARDWARE").expect("hardware");
    assert!(model_at < hardware_at);
    assert!(text.contains("●") || text.contains("•"), "model dot");
}

#[test]
fn temps_lists_all_eighteen_sensors_at_every_review_size() {
    let snap = snapshot();
    let dash = dash_state();
    let labels = [
        "Tctl", "CCD1", "CCD2", "COOL", "NV0", "NV0s1", "NV0s2", "SYS", "CPUTIN", "VRM", "AUX0",
        "AUX2", "AUX3", "AUX4", "NIC", "V100", "V100M", "3090",
    ];
    for (cols, rows) in [(80u16, 24u16), (102, 30), (120, 36), (140, 40), (160, 44)] {
        let text = layout(cols, rows, Some(&snap), Some(&dash));
        let grid = rows_of(&text, cols);
        assert_card_borders(&grid, usize::from(cols), &format!("{cols}x{rows}"));
        assert!(text.contains("TEMPS"), "{cols}x{rows}: TEMPS missing");
        assert!(
            text.contains("18 · max"),
            "{cols}x{rows}: sensor count / peak note missing"
        );
        for label in labels {
            assert!(text.contains(label), "{cols}x{rows}: {label} missing");
        }
        for banned in ["TOK/J", "t/J", "YIELD", "Wh/1M", "kWh"] {
            assert!(!text.contains(banned), "{cols}x{rows}: {banned} leaked");
        }
    }
}

#[test]
fn every_pane_size_paints_without_border_overwrites_or_energy_units() {
    let snap = snapshot();
    let dash = dash_state();
    for cols in 60u16..=160 {
        for rows in 16u16..=44 {
            let text = layout(cols, rows, Some(&snap), Some(&dash));
            let grid = rows_of(&text, cols);
            assert_card_borders(&grid, usize::from(cols), &format!("{cols}x{rows}"));
            for banned in ["TOK/J", "t/J", "YIELD", "Wh/1M", "kWh"] {
                assert!(!text.contains(banned), "{cols}x{rows}: {banned} leaked");
            }
        }
    }
}

#[test]
fn tiny_panes_are_a_compact_summary() {
    let snap = snapshot();
    let dash = dash_state();
    let text = layout(40, 12, Some(&snap), Some(&dash));
    assert!(text.contains("NODE"), "{text:?}");
    assert!(text.contains("CRUNCHING"));
    assert!(text.contains("W 120"));
    assert!(text.contains("R 4.8k"));
    assert!(!text.contains('╭'), "no cards in the tiny fallback");

    let empty = layout(40, 12, None, None);
    assert!(empty.contains("NO DATA"));
}

#[test]
fn no_data_and_snapshot_only_states_render() {
    let no_data = layout(100, 30, None, None);
    assert!(no_data.contains("NO DATA"));
    assert!(no_data.contains("HEAT --"));
    assert!(no_data.contains("No models"));

    let snap = snapshot();
    let only_snap = layout(140, 42, Some(&snap), None);
    assert!(only_snap.contains("READY"), "state from the snapshot");
    assert!(only_snap.contains("demo-8b"), "snapshot model row");
    assert!(only_snap.contains("MODELS"));
    assert!(only_snap.contains("HARDWARE"));
    assert!(only_snap.contains("RECENT"));
}

#[test]
fn the_stale_marker_appears_in_the_footer_only() {
    let mut snap = snapshot();
    snap.t_wall_ms = now_unix_ms().saturating_sub(17_000);
    let dash = dash_state();
    let text = layout(120, 32, Some(&snap), Some(&dash));
    assert!(text.contains("stale 17s"), "stale footer");
}

// ---------------------------------------------------------------------------
// Binary

fn run_once(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_llama-view"))
        .args(args)
        .arg("--once")
        .stdin(Stdio::null())
        .output()
        .expect("run llama-view")
}

#[test]
fn the_binary_paints_a_dash_once_from_explicit_paths() {
    let dir = scratch("once");
    let snap = dir.join("snapshot.json");
    let dash = dir.join("dash.json");
    write_snapshot(&snap);
    write_dash(&dash);
    let out = run_once(&[
        "--snapshot",
        snap.to_str().expect("utf8"),
        "--dash",
        dash.to_str().expect("utf8"),
        "--colors",
        "truecolor",
    ]);
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    for needle in ["SPEED", "EFFORT", "TEMPS", "MODELS", "HARDWARE", "RECENT"] {
        assert!(stdout.contains(needle), "{needle} missing from the frame");
    }
    assert!(
        !stdout.contains('\u{1b}') || stdout.contains("\u{1b}["),
        "ANSI only"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_binary_draws_a_snapshot_without_dash_telemetry() {
    let dir = scratch("once-snap");
    let snap = dir.join("snapshot.json");
    write_snapshot(&snap);
    let missing_dash = dir.join("absent-dash.json");
    let out = run_once(&[
        "--snapshot",
        snap.to_str().expect("utf8"),
        "--dash",
        missing_dash.to_str().expect("utf8"),
        "--colors",
        "truecolor",
    ]);
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("MODELS"), "{stdout:?}");
    assert!(
        stdout.contains("demo-8b") || stdout.contains("demo-8"),
        "{stdout:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_missing_snapshot_exits_one_before_painting() {
    let dir = scratch("once-missing");
    let missing = dir.join("absent.json");
    let out = run_once(&["--snapshot", missing.to_str().expect("utf8")]);
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty(), "the terminal was not touched");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("dash"),
        "{:?}",
        String::from_utf8_lossy(&out.stderr)
    );
    let _ = std::fs::remove_dir_all(&dir);
}
