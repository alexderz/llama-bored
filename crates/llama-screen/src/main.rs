#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use llama_core::dash::DashState;
use llama_core::log::{self, Priority};
use llama_core::wire::{AiWire, ModelState, WireSnapshot};
use llama_screen::canvas::FontBank;
use llama_screen::config::Config;
use llama_screen::demo;
use llama_screen::drm_out::{ConnectorStatus, DrmDisplay};
use llama_screen::frame_out::{FrameDemand, FramePublisher};
use llama_screen::overlay::{OverlayReader, OverlayStatus};
use llama_screen::reader;
use llama_screen::render::{HEIGHT, WIDTH, render_frame};
use sd_notify::NotifyState;
use tiny_skia::Pixmap;

const USAGE: &str = "\
usage: llama-screen run --config PATH
       llama-screen check --config PATH
       llama-screen render-once --demo --out PATH.png
       llama-screen render-once --snapshot PATH --dash PATH --out PATH.png";

const DRM_STATUS_INTERVAL: Duration = Duration::from_secs(1);
const DRM_REPROBE_INTERVAL: Duration = Duration::from_secs(2);
const IDLE_POLL_INTERVAL: Duration = Duration::from_secs(1);
const MIN_IDLE_WAIT: Duration = Duration::from_millis(50);

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("check") => cmd_check(&args[1..]),
        Some("run") => cmd_run(&args[1..]),
        Some("render-once") => cmd_render_once(&args[1..]),
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn flag_value(args: &[String], flag: &str) -> Option<PathBuf> {
    args.windows(2)
        .find(|pair| pair[0] == flag)
        .map(|pair| PathBuf::from(&pair[1]))
}

fn current_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

fn telemetry_is_idle(snap: Option<&WireSnapshot>, dash: Option<&DashState>) -> bool {
    let snap_idle = snap.is_none_or(|s| {
        s.ai.state != AiWire::Loaded
            || s.ai.models.iter().all(|m| {
                !matches!(m.state, ModelState::Starting | ModelState::Stopping)
                    && m.running.unwrap_or(0) == 0
                    && m.queued.unwrap_or(0) == 0
                    && m.inflight.unwrap_or(0) == 0
            })
    });
    let dash_idle = dash.is_none_or(|d| {
        matches!(
            d.state.as_str(),
            "" | "idle" | "ready" | "ai_down" | "no_llama"
        ) && d.speed.running == 0
            && d.speed.queued == 0
            && d.speed.prefilling == 0
            && d.lanes
                .iter()
                .all(|l| !l.active && l.running == 0 && l.queued == 0)
            && d.recent.iter().all(|r| !r.live)
    });
    snap_idle && dash_idle
}

fn wait_for_demand(demand: Option<&mut FrameDemand>, timeout: Duration, now: Instant) -> bool {
    match demand {
        Some(d) => d.wait_or_sleep(timeout, now),
        None => {
            if !timeout.is_zero() {
                std::thread::sleep(timeout);
            }
            false
        }
    }
}

fn cmd_check(args: &[String]) -> ExitCode {
    let Some(path) = flag_value(args, "--config") else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    match Config::load(&path) {
        Ok(cfg) => {
            println!(
                "config ok: fps {} idle_fps {} drm {} write_frame {} frame_on_demand {} frame_path {}",
                cfg.fps,
                cfg.idle_fps,
                cfg.drm,
                cfg.write_frame,
                cfg.frame_on_demand,
                cfg.frame_path.display()
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("config: {err}");
            ExitCode::from(2)
        }
    }
}

fn cmd_render_once(args: &[String]) -> ExitCode {
    let Some(out_path) = flag_value(args, "--out") else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let is_demo = args.iter().any(|a| a == "--demo");
    let (snap, dash) = if is_demo {
        let (s, d) = demo::demo_scene();
        (Some(s), Some(d))
    } else {
        let snap = flag_value(args, "--snapshot").and_then(|p| reader::read_snapshot(&p).ok());
        let dash = flag_value(args, "--dash").and_then(|p| reader::read_dash(&p).ok());
        (snap, dash)
    };

    let Some(mut pixmap) = Pixmap::new(WIDTH, HEIGHT) else {
        eprintln!("failed to allocate 1920x1080 pixmap");
        return ExitCode::FAILURE;
    };
    let mut fonts = FontBank::load();
    let t0 = Instant::now();
    render_frame(
        &mut pixmap,
        &mut fonts,
        snap.as_ref(),
        dash.as_ref(),
        "THERMAL",
    );
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if let Err(err) = save_png(&out_path, &pixmap) {
        eprintln!("write {}: {err}", out_path.display());
        return ExitCode::FAILURE;
    }
    println!(
        "rendered {}x{} to {} in {:.1} ms",
        WIDTH,
        HEIGHT,
        out_path.display(),
        elapsed_ms
    );
    ExitCode::SUCCESS
}

fn save_png(path: &Path, pixmap: &Pixmap) -> std::io::Result<()> {
    let file = std::fs::File::create(path)?;
    let mut encoder = png::Encoder::new(file, pixmap.width(), pixmap.height());
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|e| std::io::Error::other(e.to_string()))?;
    writer
        .write_image_data(pixmap.data())
        .map_err(|e| std::io::Error::other(e.to_string()))?;
    Ok(())
}

fn cmd_run(args: &[String]) -> ExitCode {
    if rustix::process::geteuid().is_root() {
        eprintln!("refusing to run as root");
        return ExitCode::from(2);
    }
    let Some(path) = flag_value(args, "--config") else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let cfg = match Config::load(&path) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("config: {err}");
            return ExitCode::from(2);
        }
    };

    let start_now = Instant::now();
    let mut drm_display: Option<DrmDisplay> = None;
    let mut drm_active = false;
    let mut drm_asleep_logged = false;
    let mut drm_needs_present = false;
    if cfg.drm {
        match DrmDisplay::open(cfg.drm_card.as_deref()) {
            Ok(d) => {
                let (w, h) = d.resolution();
                log::emit(
                    &mut log::Stderr,
                    Priority::Info,
                    &format!("drm: opened {w}x{h} dumb-buffer scanout"),
                );
                match d.connector_status() {
                    ConnectorStatus::Active => {
                        drm_display = Some(d);
                        drm_active = true;
                        drm_needs_present = true;
                    }
                    ConnectorStatus::Asleep => {
                        drm_display = Some(d);
                        drm_asleep_logged = true;
                        log::emit(
                            &mut log::Stderr,
                            Priority::Info,
                            "drm: display asleep (DPMS); pausing scanout",
                        );
                    }
                    ConnectorStatus::Disconnected => {
                        log::emit(
                            &mut log::Stderr,
                            Priority::Info,
                            "drm: display disconnected; pausing scanout",
                        );
                    }
                }
            }
            Err(err) => {
                log::emit(
                    &mut log::Stderr,
                    Priority::Warning,
                    &format!("drm: unavailable ({err}); continuing without direct scanout"),
                );
            }
        }
    }

    let mut frame_pub = if cfg.write_frame {
        match FramePublisher::open(&cfg.frame_path) {
            Ok(p) => Some(p),
            Err(err) => {
                log::emit(
                    &mut log::Stderr,
                    Priority::Warning,
                    &format!(
                        "frame publisher: cannot open {}: {err}",
                        cfg.frame_path.display()
                    ),
                );
                None
            }
        }
    } else {
        None
    };

    if !cfg.drm && frame_pub.is_none() {
        log::emit(
            &mut log::Stderr,
            Priority::Err,
            "neither DRM output nor frame file publisher is available; exiting",
        );
        return ExitCode::FAILURE;
    }

    let Some(mut pixmap) = Pixmap::new(WIDTH, HEIGHT) else {
        eprintln!("failed to allocate pixmap");
        return ExitCode::FAILURE;
    };
    let mut fonts = FontBank::load();
    let active_period = Duration::from_secs_f64(1.0 / f64::from(cfg.fps));
    let effective_idle_fps = cfg.idle_fps.min(cfg.fps);
    let idle_period = Duration::from_secs_f64(1.0 / f64::from(effective_idle_fps));
    let mut overlay_reader = if cfg.overlay_enabled {
        Some(OverlayReader::new(
            &cfg.overlay_frame_path,
            Duration::from_secs_f64(cfg.overlay_stale_after_s),
        ))
    } else {
        None
    };

    let mut frame_demand = if frame_pub.is_some() {
        if cfg.frame_on_demand {
            match FrameDemand::new(
                &cfg.frame_path,
                Duration::from_secs_f64(cfg.frame_demand_ttl_s),
            ) {
                Ok(d) => Some(d),
                Err(err) => {
                    log::emit(
                        &mut log::Stderr,
                        Priority::Warning,
                        &format!(
                            "frame publisher: inotify unavailable ({err}); publishing continuously"
                        ),
                    );
                    Some(FrameDemand::always_active())
                }
            }
        } else {
            Some(FrameDemand::always_active())
        }
    } else {
        None
    };

    let mut overlay_active = false;
    let mut has_valid_frame = false;
    let mut last_builtin_render: Option<Instant> = None;
    let mut telemetry_idle = false;
    let mut drm_err_logged = false;
    let mut frame_err_logged = false;
    let mut cast_active = false;
    let mut cast_needs_publish = false;

    // Publish one initial frame at startup so `frame.rgb` exists on disk for
    // `llama-cast check` and for the first viewer's `open()` to succeed and
    // trigger `IN_OPEN`, then pause writes until a viewer opens it.
    if let Some(pub_) = frame_pub.as_mut() {
        let now_unix_ms = current_unix_ms();
        let initial_overlay = overlay_reader
            .as_mut()
            .map_or(OverlayStatus::Inactive, |r| {
                r.read_into_if_changed(&mut pixmap, now_unix_ms)
            });
        if matches!(initial_overlay, OverlayStatus::Updated) {
            overlay_active = true;
            has_valid_frame = true;
            log::emit(
                &mut log::Stderr,
                Priority::Info,
                "overlay: external frame active",
            );
        } else {
            let snap = reader::read_snapshot(&cfg.snapshot_path).ok();
            let dash = reader::read_dash(&cfg.dash_path).ok();
            telemetry_idle = telemetry_is_idle(snap.as_ref(), dash.as_ref());
            render_frame(
                &mut pixmap,
                &mut fonts,
                snap.as_ref(),
                dash.as_ref(),
                &cfg.led_feed_label,
            );
            last_builtin_render = Some(Instant::now());
            has_valid_frame = true;
        }
        if let Err(err) = pub_.publish(&pixmap) {
            frame_err_logged = true;
            log::emit(
                &mut log::Stderr,
                Priority::Err,
                &format!("frame publish failed: {err}"),
            );
        }
        if let Some(demand) = frame_demand.as_mut() {
            let now = Instant::now();
            demand.poll_events(now);
            cast_active = demand.is_active(now);
            if cfg.frame_on_demand {
                if cast_active {
                    log::emit(
                        &mut log::Stderr,
                        Priority::Info,
                        "frame publisher: viewer connected; publishing frames",
                    );
                } else {
                    log::emit(
                        &mut log::Stderr,
                        Priority::Info,
                        "frame publisher: no active viewers; pausing frame writes",
                    );
                }
            }
        }
    }

    let mut last_drm_check = start_now;
    let mut last_drm_reprobe = start_now;
    let _ = sd_notify::notify(&[NotifyState::Ready]);

    loop {
        let tick_start = Instant::now();

        if let Some(demand) = frame_demand.as_mut() {
            demand.poll_events(tick_start);
            let now_cast_active = demand.is_active(tick_start);
            if now_cast_active != cast_active {
                cast_active = now_cast_active;
                if cast_active {
                    cast_needs_publish = true;
                    log::emit(
                        &mut log::Stderr,
                        Priority::Info,
                        "frame publisher: viewer connected; publishing frames",
                    );
                } else {
                    log::emit(
                        &mut log::Stderr,
                        Priority::Info,
                        "frame publisher: no active viewers; pausing frame writes",
                    );
                }
            }
        }

        if cfg.drm {
            if let Some(disp) = drm_display.as_ref() {
                if tick_start.duration_since(last_drm_check) >= DRM_STATUS_INTERVAL {
                    last_drm_check = tick_start;
                    match disp.connector_status() {
                        ConnectorStatus::Disconnected => {
                            drm_display = None;
                            drm_active = false;
                            drm_asleep_logged = false;
                            drm_err_logged = false;
                            drm_needs_present = false;
                            last_drm_reprobe = tick_start;
                            log::emit(
                                &mut log::Stderr,
                                Priority::Info,
                                "drm: display disconnected; pausing scanout",
                            );
                        }
                        ConnectorStatus::Asleep => {
                            if drm_active || !drm_asleep_logged {
                                drm_active = false;
                                drm_asleep_logged = true;
                                drm_needs_present = false;
                                log::emit(
                                    &mut log::Stderr,
                                    Priority::Info,
                                    "drm: display asleep (DPMS); pausing scanout",
                                );
                            }
                        }
                        ConnectorStatus::Active => {
                            if !drm_active {
                                drm_active = true;
                                drm_asleep_logged = false;
                                drm_needs_present = true;
                                log::emit(
                                    &mut log::Stderr,
                                    Priority::Info,
                                    "drm: display awake; resuming scanout",
                                );
                            }
                        }
                    }
                }
            } else if tick_start.duration_since(last_drm_reprobe) >= DRM_REPROBE_INTERVAL {
                last_drm_reprobe = tick_start;
                if let Ok(disp) = DrmDisplay::open(cfg.drm_card.as_deref()) {
                    let (w, h) = disp.resolution();
                    log::emit(
                        &mut log::Stderr,
                        Priority::Info,
                        &format!("drm: opened {w}x{h} dumb-buffer scanout"),
                    );
                    last_drm_check = tick_start;
                    drm_err_logged = false;
                    match disp.connector_status() {
                        ConnectorStatus::Disconnected => {
                            log::emit(
                                &mut log::Stderr,
                                Priority::Info,
                                "drm: display disconnected; pausing scanout",
                            );
                        }
                        ConnectorStatus::Asleep => {
                            drm_display = Some(disp);
                            drm_active = false;
                            drm_asleep_logged = true;
                            drm_needs_present = false;
                            log::emit(
                                &mut log::Stderr,
                                Priority::Info,
                                "drm: display asleep (DPMS); pausing scanout",
                            );
                        }
                        ConnectorStatus::Active => {
                            drm_display = Some(disp);
                            drm_active = true;
                            drm_asleep_logged = false;
                            drm_needs_present = true;
                        }
                    }
                }
            }
        }

        if !drm_active && !cast_active {
            let _ = sd_notify::notify(&[NotifyState::Watchdog]);
            let wait = if cfg.drm {
                let next_drm = if drm_display.is_some() {
                    DRM_STATUS_INTERVAL.saturating_sub(tick_start.duration_since(last_drm_check))
                } else {
                    DRM_REPROBE_INTERVAL.saturating_sub(tick_start.duration_since(last_drm_reprobe))
                };
                IDLE_POLL_INTERVAL.min(next_drm.max(MIN_IDLE_WAIT))
            } else {
                IDLE_POLL_INTERVAL
            };
            wait_for_demand(frame_demand.as_mut(), wait, Instant::now());
            continue;
        }

        let now_unix_ms = current_unix_ms();
        let overlay_status = overlay_reader
            .as_mut()
            .map_or(OverlayStatus::Inactive, |r| {
                r.read_into_if_changed(&mut pixmap, now_unix_ms)
            });

        let mut frame_dirty = false;
        match overlay_status {
            OverlayStatus::Updated => {
                if !overlay_active {
                    overlay_active = true;
                    log::emit(
                        &mut log::Stderr,
                        Priority::Info,
                        "overlay: external frame active",
                    );
                }
                last_builtin_render = None;
                has_valid_frame = true;
                frame_dirty = true;
            }
            OverlayStatus::Unchanged => {
                if !overlay_active {
                    overlay_active = true;
                    log::emit(
                        &mut log::Stderr,
                        Priority::Info,
                        "overlay: external frame active",
                    );
                }
            }
            OverlayStatus::Inactive => {
                let left_overlay = overlay_active;
                if overlay_active {
                    overlay_active = false;
                    log::emit(
                        &mut log::Stderr,
                        Priority::Info,
                        "overlay: external frame unavailable; built-in telemetry",
                    );
                }
                let target_period = if telemetry_idle {
                    idle_period
                } else {
                    active_period
                };
                let wakeup_refresh = (drm_needs_present || cast_needs_publish)
                    && last_builtin_render
                        .is_none_or(|t| tick_start.duration_since(t) >= active_period);
                let builtin_due = left_overlay
                    || !has_valid_frame
                    || wakeup_refresh
                    || last_builtin_render
                        .is_none_or(|t| tick_start.duration_since(t) >= target_period);

                if builtin_due {
                    let snap = reader::read_snapshot(&cfg.snapshot_path).ok();
                    let dash = reader::read_dash(&cfg.dash_path).ok();
                    telemetry_idle = telemetry_is_idle(snap.as_ref(), dash.as_ref());
                    render_frame(
                        &mut pixmap,
                        &mut fonts,
                        snap.as_ref(),
                        dash.as_ref(),
                        &cfg.led_feed_label,
                    );
                    last_builtin_render = Some(tick_start);
                    has_valid_frame = true;
                    frame_dirty = true;
                }
            }
        }

        if drm_active
            && (frame_dirty || drm_needs_present)
            && let Some(disp) = drm_display.as_mut()
        {
            match disp.present(&pixmap) {
                Ok(()) => {
                    drm_err_logged = false;
                    drm_needs_present = false;
                }
                Err(err) => match disp.connector_status() {
                    ConnectorStatus::Disconnected => {
                        drm_display = None;
                        drm_active = false;
                        drm_asleep_logged = false;
                        drm_err_logged = false;
                        drm_needs_present = false;
                        last_drm_reprobe = Instant::now();
                        log::emit(
                            &mut log::Stderr,
                            Priority::Info,
                            "drm: display disconnected; pausing scanout",
                        );
                    }
                    ConnectorStatus::Asleep => {
                        drm_active = false;
                        drm_needs_present = false;
                        if !drm_asleep_logged {
                            drm_asleep_logged = true;
                            log::emit(
                                &mut log::Stderr,
                                Priority::Info,
                                "drm: display asleep (DPMS); pausing scanout",
                            );
                        }
                    }
                    ConnectorStatus::Active => {
                        if !drm_err_logged {
                            drm_err_logged = true;
                            log::emit(
                                &mut log::Stderr,
                                Priority::Err,
                                &format!("drm present failed: {err}"),
                            );
                        }
                    }
                },
            }
        }

        if cast_active
            && (frame_dirty || cast_needs_publish)
            && let Some(pub_) = frame_pub.as_mut()
        {
            match pub_.publish(&pixmap) {
                Ok(()) => {
                    frame_err_logged = false;
                    cast_needs_publish = false;
                }
                Err(err) if !frame_err_logged => {
                    frame_err_logged = true;
                    log::emit(
                        &mut log::Stderr,
                        Priority::Err,
                        &format!("frame publish failed: {err}"),
                    );
                }
                Err(_) => {}
            }
        }

        let _ = sd_notify::notify(&[NotifyState::Watchdog]);
        let loop_period = if !overlay_active && telemetry_idle && overlay_reader.is_none() {
            idle_period
        } else {
            active_period
        };
        let elapsed = tick_start.elapsed();
        if let Some(wait) = loop_period.checked_sub(elapsed) {
            if cast_active {
                std::thread::sleep(wait);
            } else {
                wait_for_demand(frame_demand.as_mut(), wait, Instant::now());
            }
        }
    }
}
