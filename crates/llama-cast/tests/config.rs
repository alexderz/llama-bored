//! cast.toml bounds, and the CLI surface.

mod common;

use std::net::Ipv4Addr;

use llama_cast::acl::CidrError;
use llama_cast::config::{
    Config, ConfigError, DEFAULT_GRID, Font, Palette, Source, StreamTextGate, WATCH_CONFIG_PATH,
    WatchTextState, expand, gate_stream_text, host_label, inspect_watch_show_text,
};
use llama_cast::encoder::{Codec, EncoderChoice, Settings};
use llama_cast::service::{Command, EXIT_CONFIG, parse_args};

const GOOD: &str = r#"
listen = "0.0.0.0:19478"
allow = ["192.168.1.0/24", "127.0.0.1/32"]
interface_addr = "192.168.1.20"
name = "llama-bored"
title = "llama-bored live"
fps = 2
max_clients = 2
bitrate_kbps = 4000
keyframe_s = 1
preroll_s = 3
ffmpeg = "/usr/bin/ffmpeg"
font = "12x24"
palette = "llama"
"#;

fn with(from: &str, to: &str) -> Result<Config, ConfigError> {
    assert!(GOOD.contains(from), "{from}");
    Config::from_toml(&GOOD.replace(from, to))
}

#[test]
fn the_documented_config_parses() {
    let cfg = Config::from_toml(GOOD).expect("good config");
    assert_eq!(cfg.listen.to_string(), "0.0.0.0:19478");
    assert_eq!(cfg.allow.nets().len(), 2);
    assert_eq!(cfg.interface_addr, Ipv4Addr::new(192, 168, 1, 20));
    assert_eq!(cfg.name, "llama-bored");
    assert_eq!(cfg.fps, 2);
    assert_eq!(cfg.max_clients, 2);
    assert_eq!(cfg.ffmpeg.to_str(), Some("/usr/bin/ffmpeg"));
    assert_eq!(cfg.encoder, EncoderChoice::Auto);
    assert_eq!(cfg.source, Source::Tty);
    assert_eq!(cfg.font, Some(Font::Hack12x24));
    assert_eq!(cfg.palette, Palette::Llama);
    assert_eq!(cfg.base_url(), "http://192.168.1.20:19478");
}

#[test]
fn defaults_fill_everything_but_listen_and_allow() {
    let cfg = Config::from_toml("listen = \"192.168.1.20:19478\"\nallow = [\"192.168.1.0/24\"]\n")
        .unwrap();
    // interface_addr defaults to the listen address.
    assert_eq!(cfg.interface_addr, Ipv4Addr::new(192, 168, 1, 20));
    // #21: the host name tells servers apart in the TV's list.
    assert_eq!(cfg.name, "llama-bored ({host})");
    assert_eq!(cfg.title, "tty11 on {host}");
    assert_eq!(cfg.friendly_name("box1"), "llama-bored (box1)");
    assert_eq!(cfg.item_title("box1"), "tty11 on box1");
    assert_eq!(cfg.fps, 2);
    assert_eq!(cfg.max_clients, 2);
    assert_eq!(cfg.max_clients_per_ip, 1);
    assert_eq!(cfg.stream_idle_timeout_s, 15);
    assert!(!cfg.stream_text);
    assert_eq!(
        cfg.encode_settings(),
        Settings {
            fps: 2,
            bitrate_kbps: 4000,
            keyframe_s: 1,
            preroll_s: 3,
        }
    );
    assert_eq!(cfg.ffmpeg.to_str(), Some("/usr/bin/ffmpeg"));
    assert_eq!(cfg.encoder, EncoderChoice::Auto);
    assert_eq!(cfg.source, Source::Tty);
    assert!(cfg.font.is_none(), "an omitted font stays unset");
    assert_eq!(cfg.tty_font(), Font::Hack12x24);
    assert_eq!(cfg.tty_font().file_name(), "llama-hack-12x24.psfu");
    assert_eq!(cfg.grid.to_str(), Some(DEFAULT_GRID));
    assert_eq!(
        cfg.palette,
        Palette::Llama,
        "matches the [tty] palette default"
    );
}

/// #108: absent `encoder` is `auto`. A known name is kept. Anything else
/// is a config error, before ffmpeg is asked.
#[test]
fn encoder_defaults_to_auto_and_rejects_an_unknown_name() {
    assert_eq!(
        Config::from_toml(GOOD).unwrap().encoder,
        EncoderChoice::Auto
    );
    assert_eq!(
        with(
            "font = \"12x24\"",
            "font = \"12x24\"\nencoder = \"libx264\""
        )
        .unwrap()
        .encoder,
        EncoderChoice::Pinned(Codec::Libx264)
    );
    for name in [
        "libopenh264",
        "h264_nvenc",
        "h264_qsv",
        "h264_vaapi",
        "h264_amf",
        "h264_v4l2m2m",
        "auto",
    ] {
        let cfg = with(
            "font = \"12x24\"",
            &format!("font = \"12x24\"\nencoder = \"{name}\""),
        )
        .unwrap();
        assert_eq!(cfg.encoder.label(), name);
    }
    for bad in ["libx265", "x264", "LIBX264", "", "h264_vulkan", "auto "] {
        let err = with(
            "font = \"12x24\"",
            &format!("font = \"12x24\"\nencoder = \"{bad}\""),
        );
        assert!(matches!(err, Err(ConfigError::Encoder)), "{bad}: {err:?}");
    }
}

/// #26: `palette` names tty11's colours, the same words as `[tty] palette`.
#[test]
fn palette_parses_llama_and_vga_only() {
    assert_eq!(
        with("palette = \"llama\"", "palette = \"vga\"")
            .unwrap()
            .palette,
        Palette::Vga
    );
    for bad in ["\"xterm\"", "\"VGA\"", "1"] {
        assert!(
            matches!(
                with("palette = \"llama\"", &format!("palette = {bad}")),
                Err(ConfigError::Parse(_))
            ),
            "accepted {bad}"
        );
    }
}

#[test]
fn listen_and_allow_are_required() {
    assert!(matches!(
        Config::from_toml("allow = [\"127.0.0.1/32\"]\n"),
        Err(ConfigError::Parse(_))
    ));
    assert!(matches!(
        Config::from_toml("listen = \"127.0.0.1:19478\"\n"),
        Err(ConfigError::Parse(_))
    ));
}

#[test]
fn unknown_keys_are_refused() {
    assert!(matches!(
        Config::from_toml(&format!("{GOOD}\nport = 1\n")),
        Err(ConfigError::Parse(_))
    ));
}

#[test]
fn listen_must_be_ipv4_with_a_real_port() {
    for bad in ["\"[::]:19478\"", "\"0.0.0.0\"", "\"host:19478\"", "\"\""] {
        assert!(
            matches!(with("\"0.0.0.0:19478\"", bad), Err(ConfigError::Listen(_))),
            "{bad}"
        );
    }
    assert!(matches!(
        with("0.0.0.0:19478", "0.0.0.0:0"),
        Err(ConfigError::ListenPort)
    ));
    assert!(matches!(
        with("0.0.0.0:19478", "0.0.0.0:1900"),
        Err(ConfigError::ListenPort)
    ));
}

#[test]
fn allowlist_is_validated_like_llama_metrics() {
    assert!(matches!(
        with("[\"192.168.1.0/24\", \"127.0.0.1/32\"]", "[]"),
        Err(ConfigError::AllowCount)
    ));
    let many: Vec<String> = (0..33).map(|i| format!("\"10.0.{i}.0/24\"")).collect();
    assert!(matches!(
        with(
            "[\"192.168.1.0/24\", \"127.0.0.1/32\"]",
            &format!("[{}]", many.join(", "))
        ),
        Err(ConfigError::AllowCount)
    ));
    for (bad, want) in [
        ("\"0.0.0.0/0\"", CidrError::Prefix("0.0.0.0/0".into())),
        ("\"::/0\"", CidrError::Prefix("::/0".into())),
        (
            "\"192.168.1.5/24\"",
            CidrError::HostBits("192.168.1.5/24".into()),
        ),
        ("\"192.168.1.0\"", CidrError::Syntax("192.168.1.0".into())),
        (
            "\"192.168.1.0/33\"",
            CidrError::Prefix("192.168.1.0/33".into()),
        ),
    ] {
        match with("\"192.168.1.0/24\"", bad) {
            Err(ConfigError::Allow(got)) => assert_eq!(got, want, "{bad}"),
            other => panic!("{bad}: {other:?}"),
        }
    }
    assert!(matches!(
        with("\"127.0.0.1/32\"", "\"192.168.1.0/24\""),
        Err(ConfigError::AllowDuplicate(_))
    ));
}

#[test]
fn interface_addr_rules() {
    // Required when listening on every address.
    assert!(matches!(
        with("interface_addr = \"192.168.1.20\"\n", ""),
        Err(ConfigError::InterfaceAddrMissing)
    ));
    for bad in [
        "0.0.0.0",
        "239.255.255.250",
        "255.255.255.255",
        "::1",
        "lan",
    ] {
        assert!(
            matches!(
                with("\"192.168.1.20\"", &format!("\"{bad}\"")),
                Err(ConfigError::InterfaceAddr(_))
            ),
            "{bad}"
        );
    }
    // A specific listen address must be the advertised one.
    let text = GOOD.replace("0.0.0.0:19478", "192.168.1.21:19478");
    assert!(matches!(
        Config::from_toml(&text),
        Err(ConfigError::InterfaceAddrMismatch(_, _))
    ));
}

#[test]
fn name_fps_clients_font_and_ffmpeg_bounds() {
    for bad in [
        "\"\"",
        "\" padded\"",
        "\"tab\\there\"",
        &format!("\"{}\"", "x".repeat(65)),
    ] {
        assert!(
            matches!(with("\"llama-bored\"", bad), Err(ConfigError::Name)),
            "{bad}"
        );
    }
    assert!(with("\"llama-bored\"", "\"Den <tty11> & co\"").is_ok());
    assert!(matches!(with("fps = 2", "fps = 0"), Err(ConfigError::Fps)));
    assert!(matches!(with("fps = 2", "fps = 6"), Err(ConfigError::Fps)));
    assert!(with("fps = 2", "fps = 5").is_ok());
    assert!(matches!(
        with("max_clients = 2", "max_clients = 0"),
        Err(ConfigError::MaxClients)
    ));
    assert!(matches!(
        with("max_clients = 2", "max_clients = 5"),
        Err(ConfigError::MaxClients)
    ));
    assert!(with("max_clients = 2", "max_clients = 4").is_ok());
    assert_eq!(
        with("\"12x24\"", "\"12x22\"").unwrap().font,
        Some(Font::Hack12x22)
    );
    let ten = with("\"12x24\"", "\"10x18\"").unwrap().font.unwrap();
    assert_eq!(ten, Font::Hack10x18);
    assert_eq!(ten.file_name(), "llama-hack-10x18.psfu");
    assert_eq!(ten.label(), "10x18");
    assert!(matches!(
        with("\"12x24\"", "\"8x16\""),
        Err(ConfigError::Parse(_))
    ));
    for bad in [
        "ffmpeg",
        "./ffmpeg",
        "/usr/bin/../bin/ffmpeg",
        "/usr/./bin/ffmpeg",
        "/usr//bin/ffmpeg",
        "/usr/bin/",
        "/",
        "",
    ] {
        assert!(
            matches!(
                with("\"/usr/bin/ffmpeg\"", &format!("\"{bad}\"")),
                Err(ConfigError::Ffmpeg)
            ),
            "{bad}"
        );
    }
    assert!(with("\"/usr/bin/ffmpeg\"", "\"/opt/ffmpeg/bin/ffmpeg\"").is_ok());
}

/// #21: `name` and `title` are templates; `{host}` is the only placeholder.
#[test]
fn name_and_title_templates() {
    let cfg = with("\"llama-bored live\"", "\"{host}: dashboard\"").unwrap();
    assert_eq!(cfg.item_title("box1"), "box1: dashboard");
    assert_eq!(
        cfg.friendly_name("box1"),
        "llama-bored",
        "no placeholder, kept"
    );
    let cfg = with("\"llama-bored\"", "\"AI box {host} / {host}\"").unwrap();
    assert_eq!(cfg.friendly_name("box1"), "AI box box1 / box1");
    for bad in [
        "\"{hostname}\"",
        "\"a {} b\"",
        "\"{host\"",
        "\"x}\"",
        "\"\"",
        "\" x\"",
    ] {
        assert!(
            matches!(with("\"llama-bored live\"", bad), Err(ConfigError::Title)),
            "{bad}"
        );
        assert!(
            matches!(with("\"llama-bored\"", bad), Err(ConfigError::Name)),
            "{bad}"
        );
    }
    // The expanded text is cut to 64 characters, never left with an
    // edge space.
    let long = "h".repeat(32);
    let name = expand(&format!("{} {{host}}", "n".repeat(40)), &long);
    assert_eq!(name.chars().count(), 64);
    assert_eq!(
        expand(&format!("{} {{host}}", "n".repeat(63)), "box1"),
        "n".repeat(63)
    );
}

/// #21: what goes into `{host}`: the first label of the kernel host name,
/// letters, digits, `-` and `_` only, at most 32; else a label from the
/// UDN hash (never the machine id).
#[test]
fn host_label_is_sanitised_and_capped() {
    let udn = common::UDN;
    assert_eq!(host_label(b"box1", udn), "box1");
    assert_eq!(host_label(b"box1.example.lan", udn), "box1");
    assert_eq!(host_label(b"my_box-2", udn), "my_box-2");
    assert_eq!(host_label(b"b\x1b[2Jox<x>", udn), "b2Joxx");
    assert_eq!(host_label("t\u{e9}l\u{e9}".as_bytes(), udn), "tl");
    assert_eq!(host_label(&[b'a'; 80], udn), "a".repeat(32));
    for empty in [&b""[..], b"(none)", b".lan", b"\xff\xfe"] {
        assert_eq!(host_label(empty, udn), "host-5a1e0c2d", "{empty:?}");
    }
}

/// #20: the stream knobs.
#[test]
fn bitrate_keyframe_and_preroll_bounds() {
    for ok in ["0", "500", "20000"] {
        let cfg = with("bitrate_kbps = 4000", &format!("bitrate_kbps = {ok}")).unwrap();
        assert_eq!(cfg.bitrate_kbps.to_string(), ok);
    }
    for bad in ["1", "499", "20001"] {
        assert!(
            matches!(
                with("bitrate_kbps = 4000", &format!("bitrate_kbps = {bad}")),
                Err(ConfigError::Bitrate)
            ),
            "{bad}"
        );
    }
    assert!(matches!(
        with("bitrate_kbps = 4000", "bitrate_kbps = -1"),
        Err(ConfigError::Parse(_))
    ));
    assert!(matches!(
        with("keyframe_s = 1", "keyframe_s = 0"),
        Err(ConfigError::Keyframe)
    ));
    assert!(matches!(
        with("keyframe_s = 1", "keyframe_s = 11"),
        Err(ConfigError::Keyframe)
    ));
    assert_eq!(
        with("keyframe_s = 1", "keyframe_s = 10")
            .unwrap()
            .encode_settings()
            .gop(),
        100
    );
    assert_eq!(with("preroll_s = 3", "preroll_s = 0").unwrap().preroll_s, 0);
    assert_eq!(
        with("preroll_s = 3", "preroll_s = 10").unwrap().preroll_s,
        10
    );
    assert!(matches!(
        with("preroll_s = 3", "preroll_s = 11"),
        Err(ConfigError::Preroll)
    ));
}

#[test]
fn load_caps_the_file_and_wants_a_regular_file() {
    let dir = common::scratch("config-load");
    let path = dir.join("cast.toml");
    std::fs::write(&path, GOOD).unwrap();
    assert!(Config::load(&path).is_ok());
    std::fs::write(&path, format!("{GOOD}#{}\n", "x".repeat(70 * 1024))).unwrap();
    assert!(matches!(Config::load(&path), Err(ConfigError::TooLarge)));
    assert!(matches!(Config::load(&dir), Err(ConfigError::Read(_))));
    assert!(matches!(
        Config::load(&dir.join("absent.toml")),
        Err(ConfigError::Read(_))
    ));
}

#[test]
fn cli_is_run_check_or_bye_with_a_config() {
    let args = |a: &[&str]| parse_args(a.iter().map(|s| (*s).to_owned()));
    assert_eq!(
        args(&["run", "--config", "/etc/llama-bored/cast.toml"]),
        Ok(Command::Run {
            config: "/etc/llama-bored/cast.toml".into()
        })
    );
    assert_eq!(
        args(&["check", "--config", "c.toml"]),
        Ok(Command::Check {
            config: "c.toml".into()
        })
    );
    assert_eq!(
        args(&["bye", "--config", "c.toml"]),
        Ok(Command::Bye {
            config: "c.toml".into()
        })
    );
    for bad in [
        &["run"][..],
        &["run", "--config"],
        &["run", "--config", ""],
        &["serve", "--config", "c.toml"],
        &["run", "-c", "c.toml"],
        &["run", "--config", "c.toml", "extra"],
    ] {
        assert!(args(bad).is_err(), "{bad:?}");
    }
}

/// #137: `source` and `grid`. An omitted font is 12x24 on tty and auto on
/// the grid. A set `grid` is checked in both modes; tty does not open it.
#[test]
fn source_and_grid_keys() {
    let bare = GOOD.replace("font = \"12x24\"\n", "");
    let tty = Config::from_toml(&bare).unwrap();
    assert_eq!(tty.source, Source::Tty);
    assert!(tty.font.is_none());
    assert_eq!(tty.tty_font(), Font::Hack12x24);
    assert_eq!(tty.fonts_to_load(), vec![Font::Hack12x24]);
    assert_eq!(tty.grid.to_str(), Some(DEFAULT_GRID));

    let grid = Config::from_toml(&format!("{bare}source = \"grid\"\n")).unwrap();
    assert_eq!(grid.source, Source::Grid);
    assert!(grid.font.is_none());
    assert_eq!(grid.fonts_to_load(), Font::SHIPPED.to_vec());
    assert_eq!(grid.palette, Palette::Llama, "palette is kept, and unused");

    let pinned = Config::from_toml(&format!("{bare}source = \"grid\"\nfont = \"9x18\"\n")).unwrap();
    assert_eq!(pinned.font, Some(Font::Hack9x18));
    assert_eq!(pinned.font.unwrap().file_name(), "llama-hack-9x18.psfu");
    assert_eq!(pinned.fonts_to_load(), vec![Font::Hack9x18]);
    let nine = with("\"12x24\"", "\"9x18\"").unwrap();
    assert_eq!(nine.source, Source::Tty);
    assert_eq!(nine.font, Some(Font::Hack9x18));

    let coloured = Config::from_toml(&format!(
        "{}source = \"grid\"\n",
        bare.replace("palette = \"llama\"", "palette = \"vga\"")
    ))
    .unwrap();
    assert_eq!(coloured.palette, Palette::Vga);

    for bad in ["vcsa", "TTY", "grid ", ""] {
        let err = Config::from_toml(&format!("{bare}source = \"{bad}\"\n"));
        assert!(matches!(err, Err(ConfigError::Source)), "{bad}: {err:?}");
    }
    for bad in [
        "grid",
        "./grid",
        "/run/../grid",
        "/run/./grid",
        "/run//grid",
        "/",
        "",
    ] {
        let err = Config::from_toml(&format!("{bare}grid = \"{bad}\"\n"));
        assert!(matches!(err, Err(ConfigError::Grid)), "{bad}: {err:?}");
    }
    let err = Config::from_toml(&format!("{bare}grid = \"/tmp/a\\nb\"\n"));
    assert!(matches!(err, Err(ConfigError::Grid)), "{err:?}");
    let too_long = format!("/{}", "a".repeat(255));
    let err = Config::from_toml(&format!("{bare}grid = \"{too_long}\"\n"));
    assert!(matches!(err, Err(ConfigError::Grid)), "256 bytes");
    let fits = format!("/{}", "a".repeat(254));
    let cfg = Config::from_toml(&format!("{bare}grid = \"{fits}\"\n")).unwrap();
    assert_eq!(
        cfg.source,
        Source::Tty,
        "a grid path in tty mode is not a source"
    );
    assert_eq!(cfg.grid.to_str(), Some(fits.as_str()));
    let err = Config::from_toml(&format!("{bare}source_mode = \"grid\"\n"));
    assert!(matches!(err, Err(ConfigError::Parse(_))), "{err:?}");
}

#[test]
fn per_ip_idle_and_stream_text_bounds() {
    assert!(matches!(
        with("max_clients = 2", "max_clients = 2\nmax_clients_per_ip = 0"),
        Err(ConfigError::MaxClientsPerIp)
    ));
    assert!(matches!(
        with("max_clients = 2", "max_clients = 2\nmax_clients_per_ip = 3"),
        Err(ConfigError::MaxClientsPerIp)
    ));
    assert_eq!(
        with("max_clients = 2", "max_clients = 2\nmax_clients_per_ip = 2")
            .unwrap()
            .max_clients_per_ip,
        2
    );
    assert_eq!(
        with("max_clients = 2", "max_clients = 1\nmax_clients_per_ip = 1")
            .unwrap()
            .max_clients_per_ip,
        1
    );
    assert!(matches!(
        with("fps = 2", "fps = 2\nstream_idle_timeout_s = 4"),
        Err(ConfigError::StreamIdleTimeout)
    ));
    assert!(matches!(
        with("fps = 2", "fps = 2\nstream_idle_timeout_s = 301"),
        Err(ConfigError::StreamIdleTimeout)
    ));
    assert_eq!(
        with("fps = 2", "fps = 2\nstream_idle_timeout_s = 5")
            .unwrap()
            .stream_idle_timeout_s,
        5
    );
    assert_eq!(
        with("fps = 2", "fps = 2\nstream_idle_timeout_s = 300")
            .unwrap()
            .stream_idle_timeout_s,
        300
    );
    assert!(
        with("fps = 2", "fps = 2\nstream_text = true")
            .unwrap()
            .stream_text
    );
}

#[test]
fn watch_show_text_gates_the_stream() {
    let dir = common::scratch("watch-text");
    let path = dir.join("watch.toml");
    assert!(matches!(
        inspect_watch_show_text(&path),
        WatchTextState::Unknown(_)
    ));
    std::fs::write(&path, "[tty]\nshow_text = false\n").unwrap();
    assert_eq!(inspect_watch_show_text(&path), WatchTextState::Off);
    std::fs::write(&path, "[tty]\nshow_text = true\n").unwrap();
    assert_eq!(inspect_watch_show_text(&path), WatchTextState::On);
    std::fs::write(&path, "listen = \"127.0.0.1:1\"\n").unwrap();
    assert_eq!(
        inspect_watch_show_text(&path),
        WatchTextState::On,
        "an omitted [tty] stays fail-closed for mixed-version safety"
    );
    std::fs::write(&path, "[tty]\nfont = \"12x24\"\n").unwrap();
    assert_eq!(inspect_watch_show_text(&path), WatchTextState::On);
    std::fs::write(&path, "[tty]\nshow_text = \"yes\"\n").unwrap();
    assert!(matches!(
        inspect_watch_show_text(&path),
        WatchTextState::Unknown(_)
    ));
    std::fs::write(&path, "tty = 1\n").unwrap();
    assert!(matches!(
        inspect_watch_show_text(&path),
        WatchTextState::Unknown(_)
    ));
    std::fs::write(&path, "not toml").unwrap();
    assert!(matches!(
        inspect_watch_show_text(&path),
        WatchTextState::Unknown(_)
    ));
    std::fs::write(&path, format!("# {}\n", "x".repeat(70 * 1024))).unwrap();
    assert!(matches!(
        inspect_watch_show_text(&path),
        WatchTextState::Unknown(_)
    ));
    assert!(matches!(
        inspect_watch_show_text(&dir),
        WatchTextState::Unknown(_)
    ));

    let on = WatchTextState::On;
    let off = WatchTextState::Off;
    let unknown = WatchTextState::Unknown("missing".to_owned());
    assert_eq!(gate_stream_text(&on, true), StreamTextGate::Allow);
    assert_eq!(gate_stream_text(&unknown, true), StreamTextGate::Allow);
    assert_eq!(gate_stream_text(&off, false), StreamTextGate::Allow);
    match gate_stream_text(&on, false) {
        StreamTextGate::Deny(message) => {
            assert!(!message.starts_with('/'), "{message}");
            assert!(message.contains("show_text enabled"), "{message}");
            assert!(message.contains("enabled or omitted"), "{message}");
            assert!(message.contains("prompt and output text"), "{message}");
            assert!(message.contains("tty11"), "{message}");
            assert!(message.contains(WATCH_CONFIG_PATH), "{message}");
            assert!(message.contains("stream_text = true"), "{message}");
        }
        other => panic!("{other:?}"),
    }
    match gate_stream_text(&unknown, false) {
        StreamTextGate::Deny(message) => {
            assert!(
                message.contains("cannot confirm [tty] show_text = false"),
                "{message}"
            );
            assert!(message.contains("missing"), "{message}");
            assert!(message.contains(WATCH_CONFIG_PATH), "{message}");
            assert!(message.contains("show_text = false"), "{message}");
            assert!(message.contains("stream_text = true"), "{message}");
            assert!(message.contains("cast.toml"), "{message}");
            assert_eq!(EXIT_CONFIG, 2);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(gate_stream_text(&unknown, true), StreamTextGate::Allow);
}

#[test]
fn a_linked_watch_config_is_unreadable() {
    let dir = common::scratch("watch-link");
    let real = dir.join("real.toml");
    std::fs::write(&real, "[tty]\nshow_text = false\n").unwrap();
    let link = dir.join("watch.toml");
    std::os::unix::fs::symlink(&real, &link).unwrap();
    assert!(
        matches!(inspect_watch_show_text(&link), WatchTextState::Unknown(_)),
        "a symlink watch.toml must not be followed"
    );
    assert_eq!(inspect_watch_show_text(&real), WatchTextState::Off);
}

#[test]
fn frame_source_config_parses_and_loads_zero_console_fonts() {
    let text = "listen = \"127.0.0.1:19478\"\nallow = [\"127.0.0.1/32\"]\nsource = \"frame\"\nframe = \"/run/llama-screen/frame.rgb\"\n";
    let cfg = Config::from_toml(text).expect("frame config");
    assert_eq!(cfg.source, Source::Frame);
    assert_eq!(
        cfg.frame,
        std::path::PathBuf::from("/run/llama-screen/frame.rgb")
    );
    assert!(cfg.fonts_to_load().is_empty());
}
