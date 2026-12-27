//! External 320x320 overlay: fresh overlay overrides the built-in dial in
//! stream mode, disc mask applies, stale/missing/refused files fall back, and
//! disabled config ignores the overlay.

use std::collections::BTreeSet;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use kraken_lcd::config::{Config, ValidConfig};
use kraken_lcd::device::proto::Cmd;
use kraken_lcd::device::{FakeLcd, LcdSink, Record, SinkError};
use kraken_lcd::log;
use kraken_lcd::overlay_reader::OverlayReader;
use kraken_lcd::render::Frame;
use kraken_lcd::service::{self, Clock, LoopExit, LoopInput, Notifier, Sampler, Stop};
use llama_core::framefile::{
    FrameHeader, HEADER_BYTES, KRAKEN_FILE_BYTES, KRAKEN_HEIGHT, KRAKEN_PAYLOAD_BYTES,
    KRAKEN_WIDTH, encode_header,
};
use llama_core::sample::{AiState, Snapshot};

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("kraken-overlay-{label}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("scratch");
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const NOW_SECS: u64 = 1_700_000_000;
const NOW_MS: u64 = NOW_SECS * 1_000;

fn overlay_rgb(seed: u8) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(KRAKEN_PAYLOAD_BYTES);
    for _ in 0..KRAKEN_PAYLOAD_BYTES / 3 {
        rgb.push(seed.saturating_add(1));
        rgb.push(seed.saturating_add(2));
        rgb.push(seed.saturating_add(3));
    }
    rgb
}

fn overlay_bytes(seq: u32, unix_ms: u64, rgb: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0_u8; KRAKEN_FILE_BYTES];
    bytes[..HEADER_BYTES].copy_from_slice(&encode_header(FrameHeader {
        width: KRAKEN_WIDTH,
        height: KRAKEN_HEIGHT,
        seq,
        unix_ms,
    }));
    bytes[HEADER_BYTES..].copy_from_slice(rgb);
    bytes
}

fn write_overlay(path: &Path, seq: u32, unix_ms: u64, seed: u8) -> Vec<u8> {
    let rgb = overlay_rgb(seed);
    let bytes = overlay_bytes(seq, unix_ms, &rgb);
    std::fs::write(path, &bytes).expect("write overlay");
    bytes
}

fn expected_packed(seed: u8) -> Vec<u8> {
    let frame = Frame::from_rgb24(&overlay_rgb(seed)).expect("frame");
    kraken_lcd::device::proto::pack(&frame, 0, 0).expect("pack")
}

fn config(dir: &Path, mode: &str, overlay_enabled: bool, stale_after_s: f64) -> ValidConfig {
    let path = dir.join("config.toml");
    std::fs::write(
        &path,
        format!(
            "[writer]\ntick_s = 0.5\n[upload]\nmode = \"{mode}\"\nstream_fps = 10\nmin_interval_s = 10\nfail_limit = 3\n[overlay]\nenabled = {overlay_enabled}\nstale_after_s = {stale_after_s}\n"
        ),
    )
    .expect("config");
    Config::load_validated(&path).expect("valid config")
}

fn snap(mono: Instant, wall: SystemTime) -> Snapshot {
    Snapshot {
        t_mono: mono,
        t_wall: wall,
        load: Some(42.0),
        activity: None,
        cpu_pct: Some(30.0),
        cpu_topk_pct: Some(42.0),
        gpu_pct: Some(8.0),
        mem_pct: Some(40.0),
        coolant_c: Some(36.0),
        cpu_c: Some(42.0),
        gpu_c: Some(51.0),
        ai: AiState::Idle,
        models: Vec::new(),
        tokens: None,
        errors: BTreeSet::new(),
    }
}

struct FakeClock {
    mono: Arc<Mutex<Instant>>,
    wall: Arc<Mutex<SystemTime>>,
}

impl FakeClock {
    fn new() -> Self {
        let origin = Instant::now();
        Self {
            mono: Arc::new(Mutex::new(origin)),
            wall: Arc::new(Mutex::new(
                SystemTime::UNIX_EPOCH + Duration::from_secs(NOW_SECS),
            )),
        }
    }
}

impl Clock for FakeClock {
    fn mono(&self) -> Instant {
        *self.mono.lock().unwrap_or_else(|err| err.into_inner())
    }

    fn wall(&self) -> SystemTime {
        *self.wall.lock().unwrap_or_else(|err| err.into_inner())
    }

    fn sleep(&mut self, d: Duration) {
        *self.mono.lock().unwrap_or_else(|err| err.into_inner()) += d;
        *self.wall.lock().unwrap_or_else(|err| err.into_inner()) += d;
    }
}

struct After(std::cell::Cell<u32>);

impl After {
    fn ticks(n: u32) -> Self {
        Self(std::cell::Cell::new(n))
    }
}

impl Stop for After {
    fn requested(&self) -> bool {
        let n = self.0.get();
        if n == 0 {
            true
        } else {
            self.0.set(n - 1);
            false
        }
    }
}

struct Quiet;

impl Notifier for Quiet {
    fn ready(&mut self) {}
    fn watchdog(&mut self) {}
    fn stopping(&mut self) {}
}

struct CaptureLog(Arc<Mutex<Vec<String>>>);

impl log::Sink for CaptureLog {
    fn write_line(&mut self, line: &str) {
        self.0
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .push(line.to_owned());
    }
}

impl log::Sink for &mut CaptureLog {
    fn write_line(&mut self, line: &str) {
        (*self).write_line(line);
    }
}

fn capture() -> (CaptureLog, Arc<Mutex<Vec<String>>>) {
    let lines = Arc::new(Mutex::new(Vec::new()));
    (CaptureLog(Arc::clone(&lines)), lines)
}

struct StaticSampler;

impl Sampler for StaticSampler {
    fn sample(&mut self, mono: Instant, wall: SystemTime) -> Snapshot {
        snap(mono, wall)
    }
}

#[derive(Clone)]
struct SharedLcd(Arc<Mutex<FakeLcd>>);

impl SharedLcd {
    fn new() -> Self {
        Self(Arc::new(Mutex::new(FakeLcd::new())))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, FakeLcd> {
        self.0.lock().unwrap_or_else(|err| err.into_inner())
    }

    fn bulks(&self) -> Vec<Vec<u8>> {
        self.lock()
            .records()
            .iter()
            .filter_map(|record| match record {
                Record::Bulk(bytes) => Some(bytes.clone()),
                _ => None,
            })
            .collect()
    }

    fn events(&self) -> Vec<Record> {
        self.lock().records().to_vec()
    }
}

impl LcdSink for SharedLcd {
    fn show(&mut self, frame: &Frame) -> Result<(), SinkError> {
        self.lock().show(frame)
    }
    fn show_slot(&mut self, slot: u8, frame: &Frame) -> Result<(), SinkError> {
        self.lock().show_slot(slot, frame)
    }
    fn restore_stock(&mut self) {
        self.lock().restore_stock();
    }
    fn needs_reupload(&mut self) {
        self.lock().needs_reupload();
    }
    fn tick(&mut self) -> Result<(), SinkError> {
        self.lock().tick()
    }
    fn blocked(&mut self) -> bool {
        self.lock().blocked()
    }
}

fn run_stream(
    config: &ValidConfig,
    overlay_path: &Path,
    ticks: u32,
) -> (Vec<Vec<u8>>, Vec<String>) {
    let mut clock = FakeClock::new();
    let lcd = SharedLcd::new();
    let (mut log, lines) = capture();
    let mut assets = kraken_lcd::render::Assets::load().expect("assets");
    let reader = OverlayReader::new(overlay_path, Duration::from_secs(5));
    let sink = lcd.clone();
    let exit = service::run_loop_with_overlay(
        LoopInput {
            config,
            sampler: StaticSampler,
            clock: &mut clock,
            notify: &mut Quiet,
            stop: After::ticks(ticks),
            log: &mut log,
            open: move || Ok(sink.clone()),
            assets: &mut assets,
            latch_at_start: false,
            halt: service::NoHaltWatch,
        },
        reader,
    );
    assert_eq!(exit, LoopExit::Stopped);
    let rows = lines.lock().unwrap_or_else(|err| err.into_inner()).clone();
    (lcd.bulks(), rows)
}

#[test]
fn fresh_overlay_overrides_the_dial_in_stream_mode() {
    let scratch = Scratch::new("stream");
    let cfg = config(&scratch.0, "stream", true, 5.0);
    let path = scratch.0.join("kraken.rgb");
    write_overlay(&path, 1, NOW_MS, 100);
    let (bulks, logs) = run_stream(&cfg, &path, 2);
    assert!(!bulks.is_empty(), "stream uploaded frames");
    assert_eq!(bulks[0], expected_packed(100), "overlay frame was shown");
    assert_eq!(
        logs.iter()
            .filter(|line| line.contains("overlay: external frame active"))
            .count(),
        1,
        "activation logged once: {logs:?}"
    );
}

#[test]
fn stale_and_missing_overlay_fall_back_to_the_dial() {
    for (label, write) in [("stale", true), ("missing", false)] {
        let scratch = Scratch::new(label);
        let cfg = config(&scratch.0, "stream", true, 5.0);
        let path = scratch.0.join("kraken.rgb");
        if write {
            write_overlay(&path, 1, NOW_MS - 6_000, 100);
        }
        let (bulks, logs) = run_stream(&cfg, &path, 2);
        assert!(!bulks.is_empty(), "{label}: built-in dial uploaded");
        assert!(
            bulks.iter().all(|bytes| bytes != &expected_packed(100)),
            "{label}: overlay must not be shown"
        );
        assert!(
            logs.iter()
                .all(|line| !line.contains("overlay: external frame active")),
            "{label}: no activation log: {logs:?}"
        );
    }
}

#[test]
fn disabled_config_ignores_a_fresh_overlay_file() {
    let scratch = Scratch::new("disabled");
    let cfg = config(&scratch.0, "stream", false, 5.0);
    let path = scratch.0.join("kraken.rgb");
    write_overlay(&path, 1, NOW_MS, 100);
    let (bulks, logs) = run_stream(&cfg, &path, 2);
    assert!(!bulks.is_empty());
    assert!(
        bulks.iter().all(|bytes| bytes != &expected_packed(100)),
        "disabled overlay ignored"
    );
    assert!(
        logs.iter().all(|line| !line.contains("overlay:")),
        "{logs:?}"
    );
}

#[test]
fn reader_refuses_symlink_world_writable_and_wrong_size() {
    let scratch = Scratch::new("reader");
    let real = scratch.0.join("real.rgb");
    write_overlay(&real, 1, NOW_MS, 7);
    let link = scratch.0.join("link.rgb");
    std::os::unix::fs::symlink(&real, &link).expect("symlink");
    let mut reader = OverlayReader::new(&link, Duration::from_secs(5));
    assert!(reader.read(NOW_MS).is_none(), "symlink refused");

    let world = scratch.0.join("world.rgb");
    write_overlay(&world, 1, NOW_MS, 7);
    std::fs::set_permissions(&world, std::fs::Permissions::from_mode(0o666))
        .expect("world writable");
    let mut reader = OverlayReader::new(&world, Duration::from_secs(5));
    assert!(reader.read(NOW_MS).is_none(), "world-writable refused");

    let short = scratch.0.join("short.rgb");
    std::fs::write(&short, vec![0_u8; 64]).expect("short");
    let mut reader = OverlayReader::new(&short, Duration::from_secs(5));
    assert!(reader.read(NOW_MS).is_none(), "wrong size refused");
}

#[test]
fn frame_from_rgb24_applies_the_disc_mask() {
    let frame = Frame::from_rgb24(&vec![255_u8; KRAKEN_PAYLOAD_BYTES]).expect("frame");
    let corner = frame.0.pixel(0, 0).expect("pixel");
    assert_eq!((corner.red(), corner.green(), corner.blue()), (0, 0, 0));
    let centre = frame.0.pixel(160, 160).expect("pixel");
    assert_eq!(
        (centre.red(), centre.green(), centre.blue()),
        (255, 255, 255)
    );
    assert!(Frame::from_rgb24(&[0_u8; 10]).is_none());
}

struct ChangeModeSampler {
    overlay_path: PathBuf,
    tick: u32,
}

impl Sampler for ChangeModeSampler {
    fn sample(&mut self, mono: Instant, wall: SystemTime) -> Snapshot {
        let wall_ms = wall
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
        match self.tick {
            // Ticks 0..=11 (0s..22s, > 2x min_interval_s=10s): seq 1 stays fresh and unchanged.
            0..=11 => {
                write_overlay(&self.overlay_path, 1, wall_ms, 100);
            }
            // Tick 12 (24s): seq changes to 2.
            12 => {
                write_overlay(&self.overlay_path, 2, wall_ms, 150);
            }
            // Tick 13+ (26s..): overlay disappears.
            13 => {
                let _ = std::fs::remove_file(&self.overlay_path);
            }
            _ => {}
        }
        self.tick += 1;
        snap(mono, wall)
    }
}

#[test]
fn change_mode_uploads_on_seq_change_skips_unchanged_and_falls_back() {
    let scratch = Scratch::new("change-mode");
    let path = scratch.0.join("config.toml");
    std::fs::write(
        &path,
        "[writer]\ntick_s = 2.0\n[upload]\nmode = \"change\"\nmin_interval_s = 10\nfail_limit = 3\n[overlay]\nenabled = true\nstale_after_s = 5.0\n",
    )
    .expect("config");
    let cfg = Config::load_validated(&path).expect("valid config");
    let overlay_path = scratch.0.join("kraken.rgb");
    let mut clock = FakeClock::new();
    let lcd = SharedLcd::new();
    let (mut log, lines) = capture();
    let mut assets = kraken_lcd::render::Assets::load().expect("assets");
    let reader = OverlayReader::new(&overlay_path, Duration::from_secs(5));
    let sink = lcd.clone();
    let exit = service::run_loop_with_overlay(
        LoopInput {
            config: &cfg,
            sampler: ChangeModeSampler {
                overlay_path: overlay_path.clone(),
                tick: 0,
            },
            clock: &mut clock,
            notify: &mut Quiet,
            stop: After::ticks(24),
            log: &mut log,
            open: move || Ok(sink.clone()),
            assets: &mut assets,
            latch_at_start: false,
            halt: service::NoHaltWatch,
        },
        reader,
    );
    assert_eq!(exit, LoopExit::Stopped);
    let bulks = lcd.bulks();
    assert_eq!(
        bulks.len(),
        3,
        "expected exactly 3 uploads (seq 1, seq 2, built-in fallback), got {}",
        bulks.len()
    );
    assert_eq!(bulks[0], expected_packed(100), "seq 1 uploaded once");
    assert_eq!(bulks[1], expected_packed(150), "seq 2 uploaded on change");
    assert_ne!(
        bulks[2],
        expected_packed(100),
        "fallback is not seq 1 overlay"
    );
    assert_ne!(
        bulks[2],
        expected_packed(150),
        "fallback is not seq 2 overlay"
    );
    let rows = lines.lock().unwrap_or_else(|err| err.into_inner()).clone();
    assert_eq!(
        rows.iter()
            .filter(|line| line.contains("overlay: external frame active"))
            .count(),
        1
    );
    assert_eq!(
        rows.iter()
            .filter(|line| line.contains("overlay: external frame unavailable; built-in dial"))
            .count(),
        1
    );
}

struct WatchDownSampler {
    overlay_path: PathBuf,
    tick: u32,
    down_start: u32,
    down_end: u32,
}

impl Sampler for WatchDownSampler {
    fn sample(&mut self, mono: Instant, wall: SystemTime) -> Snapshot {
        let wall_ms = wall
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
        // Keep the exact same overlay (seq = 1, seed = 100) fresh on every tick.
        write_overlay(&self.overlay_path, 1, wall_ms, 100);
        let mut s = snap(mono, wall);
        if self.tick >= self.down_start && self.tick < self.down_end {
            s.ai = AiState::NoData;
        }
        self.tick += 1;
        s
    }
}

#[test]
fn watch_down_restore_and_recovery_reuploads_unchanged_overlay_in_stream_mode() {
    let scratch = Scratch::new("watch-down-stream");
    let path = scratch.0.join("config.toml");
    std::fs::write(
        &path,
        "[writer]\ntick_s = 0.5\n[snapshot]\nwatch_down_stock_after_s = 5\nwatch_down_restore_min_s = 60\n[upload]\nmode = \"stream\"\nstream_fps = 10\nmin_interval_s = 10\nfail_limit = 3\n[overlay]\nenabled = true\nstale_after_s = 5.0\n",
    )
    .expect("config");
    let cfg = Config::load_validated(&path).expect("valid config");
    let overlay_path = scratch.0.join("kraken.rgb");
    let mut clock = FakeClock::new();
    let lcd = SharedLcd::new();
    let (mut log, _) = capture();
    let mut assets = kraken_lcd::render::Assets::load().expect("assets");
    let reader = OverlayReader::new(&overlay_path, Duration::from_secs(5));
    let sink = lcd.clone();
    let exit = service::run_loop_with_overlay(
        LoopInput {
            config: &cfg,
            // 10 fps = 100 ms/tick: ticks 0..5 fresh, 5..70 down (6.5 s > 5 s), 70..80 recovered.
            sampler: WatchDownSampler {
                overlay_path: overlay_path.clone(),
                tick: 0,
                down_start: 5,
                down_end: 70,
            },
            clock: &mut clock,
            notify: &mut Quiet,
            stop: After::ticks(80),
            log: &mut log,
            open: move || Ok(sink.clone()),
            assets: &mut assets,
            latch_at_start: false,
            halt: service::NoHaltWatch,
        },
        reader,
    );
    assert_eq!(exit, LoopExit::Stopped);
    let events = lcd.events();
    let expected = expected_packed(100);
    let show_liquid_pos = events
        .iter()
        .position(|r| matches!(r, Record::Cmd(Cmd::ShowLiquid)))
        .expect("watch-down triggered ShowLiquid");
    let bulk_positions: Vec<usize> = events
        .iter()
        .enumerate()
        .filter_map(|(idx, r)| match r {
            Record::Bulk(bytes) if bytes == &expected => Some(idx),
            _ => None,
        })
        .collect();
    assert_eq!(
        bulk_positions.len(),
        2,
        "expected overlay upload before watch-down and re-upload on recovery, got {bulk_positions:?}"
    );
    assert!(
        bulk_positions[0] < show_liquid_pos && show_liquid_pos < bulk_positions[1],
        "expected bulk -> ShowLiquid -> bulk, got bulks={bulk_positions:?}, show_liquid={show_liquid_pos}"
    );
}

#[test]
fn watch_down_restore_and_recovery_reuploads_unchanged_overlay_in_change_mode() {
    let scratch = Scratch::new("watch-down-change");
    let path = scratch.0.join("config.toml");
    std::fs::write(
        &path,
        "[writer]\ntick_s = 2.0\n[snapshot]\nwatch_down_stock_after_s = 5\nwatch_down_restore_min_s = 60\n[upload]\nmode = \"change\"\nmin_interval_s = 10\nfail_limit = 3\n[overlay]\nenabled = true\nstale_after_s = 5.0\n",
    )
    .expect("config");
    let cfg = Config::load_validated(&path).expect("valid config");
    let overlay_path = scratch.0.join("kraken.rgb");
    let mut clock = FakeClock::new();
    let lcd = SharedLcd::new();
    let (mut log, _) = capture();
    let mut assets = kraken_lcd::render::Assets::load().expect("assets");
    let reader = OverlayReader::new(&overlay_path, Duration::from_secs(5));
    let sink = lcd.clone();
    let exit = service::run_loop_with_overlay(
        LoopInput {
            config: &cfg,
            // tick_s = 2 s: ticks 0..2 fresh (upload at t=0), 2..14 down (t=4..26s,
            // ShowLiquid at t=10s), 14..24 recovered (t=28..46s, re-upload at t=28s).
            sampler: WatchDownSampler {
                overlay_path: overlay_path.clone(),
                tick: 0,
                down_start: 2,
                down_end: 14,
            },
            clock: &mut clock,
            notify: &mut Quiet,
            stop: After::ticks(24),
            log: &mut log,
            open: move || Ok(sink.clone()),
            assets: &mut assets,
            latch_at_start: false,
            halt: service::NoHaltWatch,
        },
        reader,
    );
    assert_eq!(exit, LoopExit::Stopped);
    let events = lcd.events();
    let expected = expected_packed(100);
    let show_liquid_pos = events
        .iter()
        .position(|r| matches!(r, Record::Cmd(Cmd::ShowLiquid)))
        .expect("watch-down triggered ShowLiquid");
    let bulk_positions: Vec<usize> = events
        .iter()
        .enumerate()
        .filter_map(|(idx, r)| match r {
            Record::Bulk(bytes) if bytes == &expected => Some(idx),
            _ => None,
        })
        .collect();
    assert_eq!(
        bulk_positions.len(),
        2,
        "expected overlay upload before watch-down and single re-upload on recovery, got {bulk_positions:?}"
    );
    assert!(
        bulk_positions[0] < show_liquid_pos && show_liquid_pos < bulk_positions[1],
        "expected bulk -> ShowLiquid -> bulk, got bulks={bulk_positions:?}, show_liquid={show_liquid_pos}"
    );
}
