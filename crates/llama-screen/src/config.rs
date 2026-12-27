//! `screen.toml` configuration for `llama-screen`.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use rustix::fs::{FileType, Mode, OFlags};
use serde::Deserialize;
use thiserror::Error;

/// Maximum config file size (64 KiB).
pub const MAX_CONFIG_BYTES: u64 = 64 * 1024;
/// Default frame rate (frames per second, pure CPU).
pub const DEFAULT_FPS: u32 = 4;
/// Default idle built-in render rate when no inference work is active.
pub const DEFAULT_IDLE_FPS: u32 = 1;
/// Maximum allowed frame rate.
pub const MAX_FPS: u32 = 10;
/// Default viewer demand TTL for on-demand `frame.rgb` publishing.
pub const DEFAULT_FRAME_DEMAND_TTL_S: f64 = 5.0;

/// Why a config file was refused.
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("cannot read config: {0}")]
    Read(String),
    #[error("config exceeds 64 KiB")]
    TooLarge,
    #[error("invalid TOML: {0}")]
    Parse(String),
    #[error("fps must be in 1..={MAX_FPS}")]
    Fps,
    #[error("idle_fps must be in 1..={MAX_FPS}")]
    IdleFps,
    #[error("frame_demand_ttl_s must be finite and in 1.0..=60.0")]
    FrameDemandTtl,
    #[error("path must be absolute and normalised")]
    Path,
    #[error("overlay_stale_after_s must be finite and in 0.5..=60.0")]
    OverlayStaleAfter,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Raw {
    #[serde(default = "default_fps")]
    fps: u32,
    #[serde(default = "default_idle_fps")]
    idle_fps: u32,
    #[serde(default = "default_true")]
    drm: bool,
    #[serde(default)]
    drm_card: Option<String>,
    #[serde(default = "default_true")]
    write_frame: bool,
    #[serde(default = "default_true")]
    frame_on_demand: bool,
    #[serde(default = "default_frame_demand_ttl_s")]
    frame_demand_ttl_s: f64,
    #[serde(default = "default_frame_path")]
    frame_path: String,
    #[serde(default = "default_snapshot_path")]
    snapshot_path: String,
    #[serde(default = "default_dash_path")]
    dash_path: String,
    #[serde(default = "default_led_feed_label")]
    led_feed_label: String,
    #[serde(default)]
    overlay_enabled: bool,
    #[serde(default = "default_overlay_frame_path")]
    overlay_frame_path: String,
    #[serde(default = "default_overlay_stale_after_s")]
    overlay_stale_after_s: f64,
}

fn default_fps() -> u32 {
    DEFAULT_FPS
}

fn default_idle_fps() -> u32 {
    DEFAULT_IDLE_FPS
}

fn default_true() -> bool {
    true
}

fn default_frame_demand_ttl_s() -> f64 {
    DEFAULT_FRAME_DEMAND_TTL_S
}

fn default_frame_path() -> String {
    llama_core::framefile::FRAME_PATH.to_owned()
}

fn default_snapshot_path() -> String {
    llama_core::wire::SNAPSHOT_PATH.to_owned()
}

fn default_dash_path() -> String {
    llama_core::dash::DASH_PATH.to_owned()
}

fn default_led_feed_label() -> String {
    "THERMAL".to_owned()
}

fn default_overlay_frame_path() -> String {
    llama_core::framefile::SCREEN_OVERLAY_PATH.to_owned()
}

fn default_overlay_stale_after_s() -> f64 {
    5.0
}

/// Validated `llama-screen` configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub fps: u32,
    pub idle_fps: u32,
    pub drm: bool,
    pub drm_card: Option<PathBuf>,
    pub write_frame: bool,
    pub frame_on_demand: bool,
    pub frame_demand_ttl_s: f64,
    pub frame_path: PathBuf,
    pub snapshot_path: PathBuf,
    pub dash_path: PathBuf,
    pub led_feed_label: String,
    pub overlay_enabled: bool,
    pub overlay_frame_path: PathBuf,
    pub overlay_stale_after_s: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            fps: DEFAULT_FPS,
            idle_fps: DEFAULT_IDLE_FPS,
            drm: true,
            drm_card: None,
            write_frame: true,
            frame_on_demand: true,
            frame_demand_ttl_s: DEFAULT_FRAME_DEMAND_TTL_S,
            frame_path: PathBuf::from(llama_core::framefile::FRAME_PATH),
            snapshot_path: PathBuf::from(llama_core::wire::SNAPSHOT_PATH),
            dash_path: PathBuf::from(llama_core::dash::DASH_PATH),
            led_feed_label: default_led_feed_label(),
            overlay_enabled: false,
            overlay_frame_path: PathBuf::from(llama_core::framefile::SCREEN_OVERLAY_PATH),
            overlay_stale_after_s: default_overlay_stale_after_s(),
        }
    }
}

impl Config {
    pub fn from_toml(text: &str) -> Result<Self, ConfigError> {
        let raw: Raw = toml::from_str(text).map_err(|e| ConfigError::Parse(e.to_string()))?;
        if raw.fps == 0 || raw.fps > MAX_FPS {
            return Err(ConfigError::Fps);
        }
        if raw.idle_fps == 0 || raw.idle_fps > MAX_FPS {
            return Err(ConfigError::IdleFps);
        }
        if !raw.frame_demand_ttl_s.is_finite() || !(1.0..=60.0).contains(&raw.frame_demand_ttl_s) {
            return Err(ConfigError::FrameDemandTtl);
        }
        let check_abs = |s: &str| -> Result<PathBuf, ConfigError> {
            let p = Path::new(s);
            if !p.is_absolute()
                || s.contains("..")
                || s.len() > 255
                || s.chars().any(char::is_control)
            {
                return Err(ConfigError::Path);
            }
            Ok(p.to_path_buf())
        };
        let drm_card = match raw.drm_card.as_deref() {
            Some(p) => Some(check_abs(p)?),
            None => None,
        };
        Ok(Self {
            fps: raw.fps,
            idle_fps: raw.idle_fps,
            drm: raw.drm,
            drm_card,
            write_frame: raw.write_frame,
            frame_on_demand: raw.frame_on_demand,
            frame_demand_ttl_s: raw.frame_demand_ttl_s,
            frame_path: check_abs(&raw.frame_path)?,
            snapshot_path: check_abs(&raw.snapshot_path)?,
            dash_path: check_abs(&raw.dash_path)?,
            led_feed_label: raw
                .led_feed_label
                .chars()
                .filter(|c| c.is_ascii() && !c.is_ascii_control())
                .take(16)
                .collect(),
            overlay_enabled: raw.overlay_enabled,
            overlay_frame_path: check_abs(&raw.overlay_frame_path)?,
            overlay_stale_after_s: {
                let stale = raw.overlay_stale_after_s;
                if !stale.is_finite() || !(0.5..=60.0).contains(&stale) {
                    return Err(ConfigError::OverlayStaleAfter);
                }
                stale
            },
        })
    }

    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let bytes = read_regular_capped(path, MAX_CONFIG_BYTES as usize)?;
        let text = String::from_utf8(bytes).map_err(|e| ConfigError::Read(e.to_string()))?;
        Self::from_toml(&text)
    }
}

/// Open `path` with `O_NOFOLLOW | O_NONBLOCK`, require a regular file by
/// `fstat` on the opened descriptor, and read at most `cap` bytes.
///
/// This mirrors `reader::read_regular_capped` so a symlink, a FIFO or a file
/// that grows between `stat` and `read` is refused without a TOCTOU window.
fn read_regular_capped(path: &Path, cap: usize) -> Result<Vec<u8>, ConfigError> {
    let fd = rustix::fs::open(
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NOCTTY | OFlags::CLOEXEC | OFlags::NONBLOCK,
        Mode::empty(),
    )
    .map_err(|e| ConfigError::Read(e.to_string()))?;
    let stat = rustix::fs::fstat(&fd).map_err(|e| ConfigError::Read(e.to_string()))?;
    if !FileType::from_raw_mode(stat.st_mode).is_file() {
        return Err(ConfigError::Read("not a regular file".into()));
    }
    let mut out = Vec::new();
    let limit = u64::try_from(cap).unwrap_or(u64::MAX).saturating_add(1);
    File::from(fd)
        .take(limit)
        .read_to_end(&mut out)
        .map_err(|e| ConfigError::Read(e.to_string()))?;
    if out.len() > cap {
        return Err(ConfigError::TooLarge);
    }
    Ok(out)
}
