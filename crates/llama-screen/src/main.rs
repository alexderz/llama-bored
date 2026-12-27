#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use llama_core::log::{self, Priority};
use llama_screen::canvas::FontBank;
use llama_screen::config::Config;
use llama_screen::demo;
use llama_screen::drm_out::DrmDisplay;
use llama_screen::frame_out::FramePublisher;
use llama_screen::overlay::OverlayReader;
use llama_screen::reader;
use llama_screen::render::{HEIGHT, WIDTH, render_frame};
use sd_notify::NotifyState;
use tiny_skia::Pixmap;

const USAGE: &str = "\
usage: llama-screen run --config PATH
       llama-screen check --config PATH
       llama-screen render-once --demo --out PATH.png
       llama-screen render-once --snapshot PATH --dash PATH --out PATH.png";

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

fn cmd_check(args: &[String]) -> ExitCode {
    let Some(path) = flag_value(args, "--config") else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    match Config::load(&path) {
        Ok(cfg) => {
            println!(
                "config ok: fps {} drm {} write_frame {} frame_path {}",
                cfg.fps,
                cfg.drm,
                cfg.write_frame,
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

    let mut drm_display = if cfg.drm {
        match DrmDisplay::open(cfg.drm_card.as_deref()) {
            Ok(d) => {
                let (w, h) = d.resolution();
                log::emit(
                    &mut log::Stderr,
                    Priority::Info,
                    &format!("drm: opened {w}x{h} dumb-buffer scanout"),
                );
                Some(d)
            }
            Err(err) => {
                log::emit(
                    &mut log::Stderr,
                    Priority::Warning,
                    &format!("drm: unavailable ({err}); continuing without direct scanout"),
                );
                None
            }
        }
    } else {
        None
    };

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

    if drm_display.is_none() && frame_pub.is_none() {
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
    let period = Duration::from_secs_f64(1.0 / f64::from(cfg.fps));
    let mut overlay_reader = if cfg.overlay_enabled {
        Some(OverlayReader::new(
            &cfg.overlay_frame_path,
            Duration::from_secs_f64(cfg.overlay_stale_after_s),
        ))
    } else {
        None
    };
    let mut overlay_active = false;
    let _ = sd_notify::notify(&[NotifyState::Ready]);

    let mut drm_err_logged = false;
    let mut frame_err_logged = false;

    loop {
        let tick_start = Instant::now();
        let now_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
        let has_overlay = overlay_reader
            .as_mut()
            .is_some_and(|reader| reader.read_into(&mut pixmap, now_unix_ms));
        if has_overlay {
            if !overlay_active {
                overlay_active = true;
                log::emit(
                    &mut log::Stderr,
                    Priority::Info,
                    "overlay: external frame active",
                );
            }
        } else {
            if overlay_active {
                overlay_active = false;
                log::emit(
                    &mut log::Stderr,
                    Priority::Info,
                    "overlay: external frame unavailable; built-in telemetry",
                );
            }
            let snap = reader::read_snapshot(&cfg.snapshot_path).ok();
            let dash = reader::read_dash(&cfg.dash_path).ok();
            render_frame(
                &mut pixmap,
                &mut fonts,
                snap.as_ref(),
                dash.as_ref(),
                &cfg.led_feed_label,
            );
        }

        if let Some(disp) = drm_display.as_mut() {
            match disp.present(&pixmap) {
                Ok(()) => drm_err_logged = false,
                Err(err) if !drm_err_logged => {
                    drm_err_logged = true;
                    log::emit(
                        &mut log::Stderr,
                        Priority::Err,
                        &format!("drm present failed: {err}"),
                    );
                }
                Err(_) => {}
            }
        }

        if let Some(pub_) = frame_pub.as_mut() {
            match pub_.publish(&pixmap) {
                Ok(()) => frame_err_logged = false,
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
        let elapsed = tick_start.elapsed();
        if let Some(wait) = period.checked_sub(elapsed) {
            std::thread::sleep(wait);
        }
    }
}
