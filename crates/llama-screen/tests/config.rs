//! `screen.toml` parsing and validation: defaults, the shipped example, and
//! every refusal the service relies on (fps bounds, unsafe paths, unknown keys).

use std::path::{Path, PathBuf};

use llama_screen::config::{
    Config, ConfigError, DEFAULT_FPS, DEFAULT_FRAME_DEMAND_TTL_S, DEFAULT_IDLE_FPS, MAX_FPS,
};

fn example_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packaging/screen.example.toml")
}

#[test]
fn empty_config_uses_safe_defaults() {
    let cfg = Config::from_toml("").expect("empty config is valid");
    assert_eq!(cfg.fps, DEFAULT_FPS);
    assert_eq!(cfg.fps, 4);
    assert_eq!(cfg.idle_fps, DEFAULT_IDLE_FPS);
    assert_eq!(cfg.idle_fps, 1);
    assert!(cfg.drm, "DRM output defaults on");
    assert!(cfg.write_frame, "frame publishing defaults on");
    assert!(cfg.frame_on_demand, "frame demand gating defaults on");
    assert_eq!(cfg.frame_demand_ttl_s, DEFAULT_FRAME_DEMAND_TTL_S);
    assert_eq!(cfg.frame_demand_ttl_s, 5.0);
    assert_eq!(cfg.frame_path, PathBuf::from("/run/llama-screen/frame.rgb"));
    assert_eq!(
        cfg.snapshot_path,
        PathBuf::from("/run/llama-watch/snapshot.json")
    );
    assert_eq!(cfg.dash_path, PathBuf::from("/run/llama-watch/dash.json"));
    assert_eq!(cfg.led_feed_label, "THERMAL");
    assert_eq!(cfg.drm_card, None);
    assert!(!cfg.overlay_enabled, "overlay is opt-in");
    assert_eq!(
        cfg.overlay_frame_path,
        PathBuf::from("/run/llama-bored-overlay/screen.rgb")
    );
    assert_eq!(cfg.overlay_stale_after_s, 5.0);
}

#[test]
fn shipped_example_config_parses() {
    let cfg = Config::load(&example_path()).expect("packaging/screen.example.toml must parse");
    assert_eq!(cfg.fps, 4);
    assert_eq!(cfg.idle_fps, 1);
    assert!(cfg.drm);
    assert!(cfg.write_frame);
    assert!(cfg.frame_on_demand);
    assert_eq!(cfg.frame_demand_ttl_s, 5.0);
    assert_eq!(cfg.frame_path, PathBuf::from("/run/llama-screen/frame.rgb"));
    assert_eq!(cfg.led_feed_label, "THERMAL");
    assert!(!cfg.overlay_enabled);
}

#[test]
fn demand_and_idle_fps_fields_validate() {
    let cfg = Config::from_toml(
        "frame_on_demand = false\n\
         frame_demand_ttl_s = 12.5\n\
         idle_fps = 2\n",
    )
    .expect("valid demand and idle_fps config");
    assert!(!cfg.frame_on_demand);
    assert_eq!(cfg.frame_demand_ttl_s, 12.5);
    assert_eq!(cfg.idle_fps, 2);

    assert!(Config::from_toml("frame_demand_ttl_s = 1.0").is_ok());
    assert!(Config::from_toml("frame_demand_ttl_s = 60.0").is_ok());
    assert!(Config::from_toml("idle_fps = 1").is_ok());
    assert!(Config::from_toml(&format!("idle_fps = {MAX_FPS}")).is_ok());

    assert!(matches!(
        Config::from_toml("frame_demand_ttl_s = 0.99"),
        Err(ConfigError::FrameDemandTtl)
    ));
    assert!(matches!(
        Config::from_toml("frame_demand_ttl_s = 60.1"),
        Err(ConfigError::FrameDemandTtl)
    ));
    assert!(matches!(
        Config::from_toml("frame_demand_ttl_s = nan"),
        Err(ConfigError::FrameDemandTtl)
    ));
    assert!(matches!(
        Config::from_toml("frame_demand_ttl_s = inf"),
        Err(ConfigError::FrameDemandTtl)
    ));
    assert!(matches!(
        Config::from_toml("idle_fps = 0"),
        Err(ConfigError::IdleFps)
    ));
    assert!(matches!(
        Config::from_toml(&format!("idle_fps = {}", MAX_FPS + 1)),
        Err(ConfigError::IdleFps)
    ));
}

#[test]
fn overlay_fields_validate() {
    let cfg = Config::from_toml(
        "overlay_enabled = true\n\
         overlay_frame_path = \"/run/llama-bored-overlay/custom.rgb\"\n\
         overlay_stale_after_s = 12.5\n",
    )
    .expect("valid overlay config");
    assert!(cfg.overlay_enabled);
    assert_eq!(
        cfg.overlay_frame_path,
        PathBuf::from("/run/llama-bored-overlay/custom.rgb")
    );
    assert_eq!(cfg.overlay_stale_after_s, 12.5);

    assert!(matches!(
        Config::from_toml("overlay_stale_after_s = 0.49"),
        Err(ConfigError::OverlayStaleAfter)
    ));
    assert!(matches!(
        Config::from_toml("overlay_stale_after_s = 60.1"),
        Err(ConfigError::OverlayStaleAfter)
    ));
    assert!(matches!(
        Config::from_toml("overlay_stale_after_s = nan"),
        Err(ConfigError::OverlayStaleAfter)
    ));
    assert!(matches!(
        Config::from_toml("overlay_frame_path = \"relative/screen.rgb\""),
        Err(ConfigError::Path)
    ));
    assert!(Config::from_toml("overlay_stale_after_s = 0.5").is_ok());
    assert!(Config::from_toml("overlay_stale_after_s = 60.0").is_ok());
}

#[test]
fn fps_bounds_are_enforced() {
    assert!(matches!(
        Config::from_toml("fps = 0"),
        Err(ConfigError::Fps)
    ));
    assert!(matches!(
        Config::from_toml(&format!("fps = {}", MAX_FPS + 1)),
        Err(ConfigError::Fps)
    ));
    // Both ends of the inclusive range are accepted.
    assert_eq!(Config::from_toml("fps = 1").expect("1 fps").fps, 1);
    assert_eq!(
        Config::from_toml(&format!("fps = {MAX_FPS}"))
            .expect("max fps")
            .fps,
        MAX_FPS
    );
}

#[test]
fn relative_and_parent_paths_are_rejected() {
    for text in [
        "frame_path = \"run/frame.rgb\"",
        "frame_path = \"/run/../frame.rgb\"",
        "snapshot_path = \"snapshot.json\"",
        "dash_path = \"/run/llama-watch/../../etc/passwd\"",
        "drm_card = \"card2\"",
    ] {
        assert!(
            matches!(Config::from_toml(text), Err(ConfigError::Path)),
            "{text:?} must be rejected"
        );
    }
}

#[test]
fn absolute_paths_are_accepted() {
    let cfg = Config::from_toml(
        "frame_path = \"/run/llama-screen/a.rgb\"\n\
         snapshot_path = \"/run/llama-watch/b.json\"\n\
         dash_path = \"/run/llama-watch/c.json\"\n\
         drm_card = \"/dev/dri/card2\"\n",
    )
    .expect("absolute normalised paths");
    assert_eq!(cfg.drm_card, Some(PathBuf::from("/dev/dri/card2")));
}

#[test]
fn unknown_fields_are_rejected() {
    assert!(matches!(
        Config::from_toml("mystery = true"),
        Err(ConfigError::Parse(_))
    ));
    // Unknown fields in a valid document are rejected too, not just alone.
    assert!(matches!(
        Config::from_toml("fps = 4\nnot_a_key = 1"),
        Err(ConfigError::Parse(_))
    ));
}

#[test]
fn led_label_is_bounded_to_printable_ascii() {
    let cfg = Config::from_toml("led_feed_label = \"THÉRMAL\\u0007CORES\"")
        .expect("label is sanitised, not refused");
    assert!(
        cfg.led_feed_label
            .chars()
            .all(|c| c.is_ascii() && !c.is_ascii_control())
    );
    assert!(cfg.led_feed_label.chars().count() <= 16);
}

#[test]
fn oversized_and_non_file_configs_are_refused() {
    let scratch = Scratch::new("config-load");
    let big = scratch.path().join("big.toml");
    std::fs::write(&big, vec![b'#'; (64 * 1024) + 1]).expect("big config");
    assert!(matches!(Config::load(&big), Err(ConfigError::TooLarge)));

    let dir = scratch.path().join("dir.toml");
    std::fs::create_dir(&dir).expect("dir config");
    assert!(matches!(Config::load(&dir), Err(ConfigError::Read(_))));
}

#[test]
fn symlink_config_is_refused() {
    let scratch = Scratch::new("config-symlink");
    let real = scratch.path().join("real.toml");
    std::fs::write(&real, "fps = 4\n").expect("real config");
    let link = scratch.path().join("link.toml");
    std::os::unix::fs::symlink(&real, &link).expect("symlink");
    assert!(
        matches!(Config::load(&link), Err(ConfigError::Read(_))),
        "O_NOFOLLOW refuses a symlinked config"
    );
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("screen-config-{label}-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&path).expect("scratch");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
