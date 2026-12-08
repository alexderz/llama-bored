//! Command line. No files are opened here.

use std::path::PathBuf;

use llama_core::palette::Palette;

use crate::color::{ColorChoice, ColorMode};
use crate::pane::Fit;
use crate::screen::AttrLayout;

/// What the mirror should open and how fast it should poll.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Options {
    /// Virtual terminal number. Ignored for the vcsa path when [`Self::device`] is set.
    pub vt: u8,
    /// `--vt` was passed: that selects the vcsa source (see [`source_kind`]).
    pub vt_explicit: bool,
    /// Explicit vcsa path. `vcs` and `vcsu` are the sibling names when the file starts with `vcsa`.
    pub device: Option<PathBuf>,
    /// Frames per second, `1..=20`.
    pub fps: u8,
    pub offset_x: u16,
    pub offset_y: u16,
    /// Paint one frame and return, so a test can observe restore on exit.
    pub once: bool,
    /// `--colors`. `None`: `LLAMA_VIEW_COLORS`, else `auto`.
    pub colors: Option<ColorChoice>,
    /// `--palette`. `None`: `LLAMA_VIEW_PALETTE`, else `llama`.
    pub palette: Option<Palette>,
    /// `--font-glyphs`. `None` (`auto`): inferred from the screen.
    pub font_glyphs: Option<AttrLayout>,
    /// `--fit`: what a pane smaller than the console shows.
    pub fit: Fit,
    /// `--tmux-window-name`. Also `LLAMA_VIEW_TMUX_WINDOW`; only inside tmux.
    pub tmux_window_name: bool,
    /// `--kiosk`. Also `LLAMA_VIEW_KIOSK`. Keys do nothing, and a missing or
    /// unreadable console source shows a status line and retries instead of
    /// exiting (#104).
    pub kiosk: bool,
    /// `--source`. `None`: `--snapshot`/`--dash` or `--grid` imply a kind,
    /// else `--device`/`--vt`, else `LLAMA_VIEW_SOURCE`, else `dash` (see
    /// [`source_kind`]).
    pub source: Option<SourceKind>,
    /// `--grid`: the grid file (#107). `None`: [`DEFAULT_GRID_PATH`].
    pub grid: Option<PathBuf>,
    /// `--snapshot PATH`: the snapshot for the dash source. Implies `dash`.
    pub snapshot: Option<PathBuf>,
    /// `--dash PATH`: the dashboard telemetry for the dash source. Implies `dash`.
    pub dash: Option<PathBuf>,
    /// `--segments`: the terminal's font draws the gauge segment U+E584
    /// (#165), so grid cells keep it. Off: they show `▄`.
    pub segments: bool,
}

/// Where the cells come from.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SourceKind {
    /// `/dev/vcsaN`: what the console shows, limited to its font.
    Vcsa,
    /// llama-watch's grid file (#107): the original characters, exact RGB.
    Grid,
    /// llama-watch's snapshot and dash telemetry: the native five-zone
    /// terminal dashboard. The default, so `ssh -t host llama-view` needs no
    /// flags.
    #[default]
    Dash,
}

impl SourceKind {
    /// `dash`, `vcsa` or `grid`.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "dash" => Some(Self::Dash),
            "vcsa" => Some(Self::Vcsa),
            "grid" => Some(Self::Grid),
            _ => None,
        }
    }

    /// The name `--source` takes.
    pub fn name(self) -> &'static str {
        match self {
            Self::Dash => "dash",
            Self::Vcsa => "vcsa",
            Self::Grid => "grid",
        }
    }
}

/// Where llama-watch's `[grid]` writes unless `path` says otherwise.
pub const DEFAULT_GRID_PATH: &str = "/run/llama-watch-grid/grid";

/// Resolve the source: explicit `--source`; else `--snapshot`/`--dash`;
/// else `--grid`; else `--device` or `--vt`; else `LLAMA_VIEW_SOURCE`; else
/// `dash` (the zero-friction five-zone dashboard). An unknown value in the
/// variable is an error, like in the flag.
pub fn source_kind<F>(opts: &Options, env: F) -> Result<SourceKind, CliError>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(kind) = opts.source {
        return Ok(kind);
    }
    if opts.snapshot.is_some() || opts.dash.is_some() {
        return Ok(SourceKind::Dash);
    }
    if opts.grid.is_some() {
        return Ok(SourceKind::Grid);
    }
    if opts.device.is_some() || opts.vt_explicit {
        return Ok(SourceKind::Vcsa);
    }
    match env("LLAMA_VIEW_SOURCE") {
        Some(text) => SourceKind::parse(&text).ok_or_else(|| {
            CliError::Message(format!(
                "LLAMA_VIEW_SOURCE={text} is not dash, vcsa or grid"
            ))
        }),
        None => Ok(SourceKind::Dash),
    }
}

impl Options {
    /// The grid file to read.
    pub fn grid_path(&self) -> PathBuf {
        self.grid
            .clone()
            .unwrap_or_else(|| PathBuf::from(DEFAULT_GRID_PATH))
    }
}

impl Default for Options {
    fn default() -> Self {
        Self {
            vt: 11,
            vt_explicit: false,
            device: None,
            fps: 10,
            offset_x: 0,
            offset_y: 0,
            once: false,
            colors: None,
            palette: None,
            font_glyphs: None,
            fit: Fit::Crop,
            tmux_window_name: false,
            kiosk: false,
            source: None,
            grid: None,
            snapshot: None,
            dash: None,
            segments: false,
        }
    }
}

/// `--help`, or a message for stderr.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CliError {
    Help,
    Message(String),
}

pub const HELP: &str = "\
llama-view — native five-zone terminal dashboard (read-only)

Keys: q or Ctrl-C quits and restores the terminal.

  --source KIND   dash (default), vcsa or grid; env LLAMA_VIEW_SOURCE
                  dash: llama-watch's snapshot.json and dash.json, drawn as a
                  native five-zone terminal dashboard (SPEED, EFFORT, TEMPS,
                  MODELS, HARDWARE, TIMELINE, RECENT)
                  vcsa: read /dev/vcsaN, limited to tty11's font
                  grid: read the file llama-watch writes with `[grid] enabled`
                  (#107): the original characters (any single-width Unicode)
                  and exact RGB, for a userspace console such as kmscon
  --snapshot PATH snapshot.json for the dash source, overriding the default
                  search (/run/llama-watch-grid then /run/llama-watch);
                  implies --source dash
  --dash PATH     dash.json for the dash source, same default search;
                  implies --source dash
  --grid PATH     the grid file (default /run/llama-watch-grid/grid); implies
                  --source grid. The account must be in group llama-view. The
                  file holds the same text tty11 shows. A file with no update
                  for over 5 s is stale: an error, or under --kiosk the status
                  line \"no update for N s\"
  --vt N          console number (default 11, range 0..=63); implies vcsa
  --device PATH   vcsa path for tests; vcs and vcsu are sibling names
  --fps N         poll rate (default 10, range 1..=20)
  --offset-x N    pan the view right, in columns
  --offset-y N    pan the view down, in rows
  --fit MODE      crop (default) or center: what a pane smaller than the console
                  shows, the top-left (header, meters, RECENT) or the middle; the
                  last row then names both sizes
  --colors MODE   auto (default), truecolor, 256 or 16; env LLAMA_VIEW_COLORS
                  truecolor: the exact RGB tty11 shows (SGR 38;2 / 48;2)
                  256: the nearest xterm colour 16-255, which themes leave alone
                  16: the terminal's own 16 colours, through its theme
                  auto: truecolor when COLORTERM is truecolor or 24bit, else 256
                  (SSH does not forward COLORTERM: pass --colors truecolor or
                  set LLAMA_VIEW_COLORS=truecolor if your terminal has it)
  --palette NAME  llama (default) or vga: tty11's [tty] palette in watch.toml;
                  env LLAMA_VIEW_PALETTE
  --font-glyphs N auto (default), 256 or 512: tty11's font size in glyphs, which
                  decides how vcsa stores colours; auto infers it from blanks
  --tmux-window-name
                  inside tmux, also name the window after the model (ESC k);
                  needs `set -g allow-rename on`; env LLAMA_VIEW_TMUX_WINDOW=1
  --once          paint one frame, restore the terminal, and exit
  --segments      grid source: draw the gauge segment U+E584 (#165) as itself,
                  for a terminal whose font has that private-use glyph (a
                  half block one pixel column short); without it a segment
                  is drawn as the plain half block
  --kiosk         run as the only program on a dedicated console (#104): keys
                  do nothing, focus reporting stays off, and a missing or
                  unreadable console source shows a status line and retries
                  every 2s instead of exiting; env LLAMA_VIEW_KIOSK=1
  --help          show this text

A flag wins over its environment variable.

In tmux: the pane title (#T) is `llama-view: <model> · <host>`. Frames are
synchronized (no flicker on tmux 3.4+). With `set -g focus-events on` the
mirror drops to 1 fps while its pane is unfocused or the client detached.
Truecolor needs `set -as terminal-features ',*:RGB'` (tmux 3.2+); without it
tmux turns 24-bit colour into its own 256.

Signals: SIGWINCH is not caught (the size is read every frame). SIGTERM and
SIGHUP end llama-view without a restore; the next run, or `reset`, puts the
terminal back.

Kiosk mode (--kiosk): stdin HUP/EOF, or a terminal write failure (the
console is gone), exits 0 instead of 1 — a supervisor such as kmscon
respawns it. Usage errors still exit 2. Outside --kiosk, q/Q/Ctrl-C/Ctrl-\\
quit with exit 0; any dash, vcsa or grid open, read or decode error exits 1.
";

/// `--tmux-window-name` or `LLAMA_VIEW_TMUX_WINDOW` (`1`, `yes`, `true`,
/// `on`), and only when `TMUX` says this is a tmux pane.
pub fn tmux_window_name<F>(opts: &Options, env: F) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    let wanted = opts.tmux_window_name
        || env("LLAMA_VIEW_TMUX_WINDOW")
            .is_some_and(|v| matches!(v.as_str(), "1" | "yes" | "true" | "on"));
    wanted && env("TMUX").is_some_and(|v| !v.is_empty())
}

/// `--kiosk` or `LLAMA_VIEW_KIOSK` (`1`, `yes`, `true`, `on`). The flag wins
/// over the environment, the same as [`tmux_window_name`] (#104).
pub fn kiosk_wanted<F>(opts: &Options, env: F) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    opts.kiosk
        || env("LLAMA_VIEW_KIOSK")
            .is_some_and(|v| matches!(v.as_str(), "1" | "yes" | "true" | "on"))
}

/// Colours resolved from the flags, the environment and `COLORTERM`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ColorSettings {
    pub mode: ColorMode,
    pub palette: Palette,
}

/// Resolve `--colors` and `--palette`: the flag, else `LLAMA_VIEW_COLORS` /
/// `LLAMA_VIEW_PALETTE`, else `auto` / `llama`; `auto` then reads
/// `COLORTERM`. `env` looks a variable up (the process environment in
/// `main`, a table in tests). An unknown value in a variable is an error,
/// the same as in a flag.
pub fn color_settings<F>(opts: &Options, env: F) -> Result<ColorSettings, CliError>
where
    F: Fn(&str) -> Option<String>,
{
    let choice = match opts.colors {
        Some(choice) => choice,
        None => match env("LLAMA_VIEW_COLORS") {
            Some(text) => ColorChoice::parse(&text).ok_or_else(|| {
                CliError::Message(format!(
                    "LLAMA_VIEW_COLORS={text} is not auto, truecolor, 256 or 16"
                ))
            })?,
            None => ColorChoice::Auto,
        },
    };
    let palette = match opts.palette {
        Some(palette) => palette,
        None => match env("LLAMA_VIEW_PALETTE") {
            Some(text) => Palette::parse(&text).ok_or_else(|| {
                CliError::Message(format!("LLAMA_VIEW_PALETTE={text} is not llama or vga"))
            })?,
            None => Palette::Llama,
        },
    };
    let colorterm = env("COLORTERM");
    Ok(ColorSettings {
        mode: choice.resolve(colorterm.as_deref()),
        palette,
    })
}

/// Parse `args`, including argv0.
pub fn parse_args<I, S>(args: I) -> Result<Options, CliError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut args = args.into_iter();
    let _argv0 = args.next();
    let mut opts = Options::default();
    while let Some(arg) = args.next() {
        let arg = arg.as_ref();
        match arg {
            "--help" | "-h" => return Err(CliError::Help),
            "--source" => {
                let value = need(&mut args, "--source")?;
                opts.source = Some(SourceKind::parse(&value).ok_or_else(|| {
                    CliError::Message(format!("--source {value} is not dash, vcsa or grid"))
                })?);
            }
            "--grid" => {
                let value = need(&mut args, "--grid")?;
                opts.grid = Some(PathBuf::from(value));
            }
            "--snapshot" => {
                let value = need(&mut args, "--snapshot")?;
                opts.snapshot = Some(PathBuf::from(value));
            }
            "--dash" => {
                let value = need(&mut args, "--dash")?;
                opts.dash = Some(PathBuf::from(value));
            }
            "--vt" => {
                let value = need(&mut args, "--vt")?;
                opts.vt = parse_vt(&value)?;
                opts.vt_explicit = true;
            }
            "--device" => {
                let value = need(&mut args, "--device")?;
                opts.device = Some(PathBuf::from(value));
            }
            "--fps" => {
                let value = need(&mut args, "--fps")?;
                opts.fps = parse_fps(&value)?;
            }
            "--offset-x" => {
                let value = need(&mut args, "--offset-x")?;
                opts.offset_x = parse_u16(&value, "--offset-x")?;
            }
            "--offset-y" => {
                let value = need(&mut args, "--offset-y")?;
                opts.offset_y = parse_u16(&value, "--offset-y")?;
            }
            "--once" => opts.once = true,
            "--fit" => {
                let value = need(&mut args, "--fit")?;
                opts.fit = Fit::parse(&value).ok_or_else(|| {
                    CliError::Message(format!("--fit {value} is not crop or center"))
                })?;
            }
            "--tmux-window-name" => opts.tmux_window_name = true,
            "--kiosk" => opts.kiosk = true,
            "--segments" => opts.segments = true,
            "--colors" => {
                let value = need(&mut args, "--colors")?;
                opts.colors = Some(ColorChoice::parse(&value).ok_or_else(|| {
                    CliError::Message(format!(
                        "--colors {value} is not auto, truecolor, 256 or 16"
                    ))
                })?);
            }
            "--palette" => {
                let value = need(&mut args, "--palette")?;
                opts.palette = Some(Palette::parse(&value).ok_or_else(|| {
                    CliError::Message(format!("--palette {value} is not llama or vga"))
                })?);
            }
            "--font-glyphs" => {
                let value = need(&mut args, "--font-glyphs")?;
                opts.font_glyphs = match value.as_str() {
                    "auto" => None,
                    "256" => Some(AttrLayout::Glyphs256),
                    "512" => Some(AttrLayout::Glyphs512),
                    _ => {
                        return Err(CliError::Message(format!(
                            "--font-glyphs {value} is not auto, 256 or 512"
                        )));
                    }
                };
            }
            other => {
                return Err(CliError::Message(format!("unknown argument {other}")));
            }
        }
    }
    if opts.grid.is_some()
        && let Some(kind) = opts.source.filter(|kind| *kind != SourceKind::Grid)
    {
        return Err(CliError::Message(format!(
            "--grid needs --source grid, not --source {}",
            kind.name()
        )));
    }
    if (opts.snapshot.is_some() || opts.dash.is_some())
        && let Some(kind) = opts
            .source
            .filter(|kind| matches!(kind, SourceKind::Vcsa | SourceKind::Grid))
    {
        return Err(CliError::Message(format!(
            "--snapshot and --dash need --source dash, not --source {}",
            kind.name()
        )));
    }
    if (opts.snapshot.is_some() || opts.dash.is_some()) && opts.grid.is_some() {
        return Err(CliError::Message(
            "--snapshot and --dash cannot be combined with --grid".to_string(),
        ));
    }
    if (opts.snapshot.is_some() || opts.dash.is_some())
        && (opts.vt_explicit || opts.device.is_some())
    {
        let flag = if opts.device.is_some() {
            "--device"
        } else {
            "--vt"
        };
        return Err(CliError::Message(format!(
            "--snapshot and --dash cannot be combined with {flag}"
        )));
    }
    Ok(opts)
}

/// vcsa path, then optional vcs and vcsu siblings.
pub fn device_paths(opts: &Options) -> (PathBuf, Option<PathBuf>, Option<PathBuf>) {
    if let Some(vcsa) = &opts.device {
        let vcs = sibling(vcsa, "vcsa", "vcs");
        let vcsu = sibling(vcsa, "vcsa", "vcsu");
        (vcsa.clone(), vcs, vcsu)
    } else {
        let n = opts.vt;
        (
            PathBuf::from(format!("/dev/vcsa{n}")),
            Some(PathBuf::from(format!("/dev/vcs{n}"))),
            Some(PathBuf::from(format!("/dev/vcsu{n}"))),
        )
    }
}

fn sibling(path: &std::path::Path, from: &str, to: &str) -> Option<PathBuf> {
    let name = path.file_name()?.to_str()?;
    let rest = name.strip_prefix(from)?;
    Some(path.with_file_name(format!("{to}{rest}")))
}

fn need<I, S>(args: &mut I, flag: &str) -> Result<String, CliError>
where
    I: Iterator<Item = S>,
    S: AsRef<str>,
{
    match args.next() {
        Some(value) => Ok(value.as_ref().to_string()),
        None => Err(CliError::Message(format!("{flag} needs a value"))),
    }
}

fn parse_vt(value: &str) -> Result<u8, CliError> {
    let n: u8 = value
        .parse()
        .map_err(|_| CliError::Message(format!("--vt {value} is not a console number")))?;
    if n > 63 {
        return Err(CliError::Message(format!("--vt {value} is outside 0..=63")));
    }
    Ok(n)
}

fn parse_fps(value: &str) -> Result<u8, CliError> {
    let n: u8 = value
        .parse()
        .map_err(|_| CliError::Message(format!("--fps {value} is not a number")))?;
    if !(1..=20).contains(&n) {
        return Err(CliError::Message(format!(
            "--fps {value} is outside 1..=20"
        )));
    }
    Ok(n)
}

fn parse_u16(value: &str, flag: &str) -> Result<u16, CliError> {
    value
        .parse()
        .map_err(|_| CliError::Message(format!("{flag} {value} is not a column or row")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_tty11_at_10fps() {
        let opts = parse_args(["llama-view"]).expect("defaults");
        assert_eq!(opts.vt, 11);
        assert_eq!(opts.fps, 10);
        assert_eq!(opts.offset_x, 0);
        assert_eq!(opts.offset_y, 0);
        assert!(!opts.once);
        assert_eq!(opts.device, None);
        let (vcsa, vcs, vcsu) = device_paths(&opts);
        assert_eq!(vcsa, PathBuf::from("/dev/vcsa11"));
        assert_eq!(vcs.unwrap(), PathBuf::from("/dev/vcs11"));
        assert_eq!(vcsu.unwrap(), PathBuf::from("/dev/vcsu11"));
    }

    #[test]
    fn fps_and_vt_stay_in_range() {
        let opts = parse_args(["llama-view", "--fps", "1", "--vt", "0"]).expect("low");
        assert_eq!(opts.fps, 1);
        assert_eq!(opts.vt, 0);
        let opts = parse_args(["llama-view", "--fps", "20", "--vt", "63"]).expect("high");
        assert_eq!(opts.fps, 20);
        assert_eq!(opts.vt, 63);
        assert!(parse_args(["llama-view", "--fps", "0"]).is_err());
        assert!(parse_args(["llama-view", "--fps", "21"]).is_err());
        assert!(parse_args(["llama-view", "--vt", "64"]).is_err());
    }

    fn env_of(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        move |key| pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
    }

    #[test]
    fn colors_default_to_auto_and_llama() {
        let opts = parse_args(["llama-view"]).unwrap();
        assert_eq!(opts.colors, None);
        assert_eq!(opts.palette, None);
        assert_eq!(opts.font_glyphs, None);
        let got = color_settings(&opts, env_of(&[])).unwrap();
        assert_eq!(got.mode, ColorMode::Xterm256, "auto without COLORTERM");
        assert_eq!(got.palette, Palette::Llama);
        let got = color_settings(&opts, env_of(&[("COLORTERM", "truecolor")])).unwrap();
        assert_eq!(got.mode, ColorMode::Truecolor);
    }

    #[test]
    fn auto_matrix_over_term_and_colorterm() {
        let opts = parse_args(["llama-view"]).unwrap();
        for term in ["xterm-256color", "tmux-256color", "screen-256color"] {
            let unset = color_settings(&opts, env_of(&[("TERM", term)])).unwrap();
            assert_eq!(unset.mode, ColorMode::Xterm256, "{term} without COLORTERM");
            for colorterm in ["truecolor", "24bit"] {
                let set =
                    color_settings(&opts, env_of(&[("TERM", term), ("COLORTERM", colorterm)]))
                        .unwrap();
                assert_eq!(set.mode, ColorMode::Truecolor, "{term} {colorterm}");
            }
        }
    }

    #[test]
    fn flag_beats_env_and_env_beats_auto() {
        let env = env_of(&[
            ("LLAMA_VIEW_COLORS", "16"),
            ("LLAMA_VIEW_PALETTE", "vga"),
            ("COLORTERM", "truecolor"),
        ]);
        let bare = parse_args(["llama-view"]).unwrap();
        let got = color_settings(&bare, &env).unwrap();
        assert_eq!(got.mode, ColorMode::Ansi16, "env beats auto");
        assert_eq!(got.palette, Palette::Vga);
        let flags = parse_args(["llama-view", "--colors", "256", "--palette", "llama"]).unwrap();
        let got = color_settings(&flags, &env).unwrap();
        assert_eq!(got.mode, ColorMode::Xterm256, "flag beats env");
        assert_eq!(got.palette, Palette::Llama);
        let auto = parse_args(["llama-view", "--colors", "auto"]).unwrap();
        let got = color_settings(&auto, &env).unwrap();
        assert_eq!(
            got.mode,
            ColorMode::Truecolor,
            "--colors auto beats the env"
        );
        let truecolor = env_of(&[("LLAMA_VIEW_COLORS", "truecolor")]);
        assert_eq!(
            color_settings(&bare, truecolor).unwrap().mode,
            ColorMode::Truecolor,
            "env truecolor without COLORTERM"
        );
    }

    #[test]
    fn bad_color_values_are_refused() {
        for args in [
            &["llama-view", "--colors", "24bit"][..],
            &["llama-view", "--colors"][..],
            &["llama-view", "--palette", "xterm"][..],
            &["llama-view", "--font-glyphs", "1024"][..],
        ] {
            assert!(parse_args(args.iter().copied()).is_err(), "{args:?}");
        }
        let bare = parse_args(["llama-view"]).unwrap();
        assert!(color_settings(&bare, env_of(&[("LLAMA_VIEW_COLORS", "lots")])).is_err());
        assert!(color_settings(&bare, env_of(&[("LLAMA_VIEW_PALETTE", "VGA")])).is_err());
        let glyphs = parse_args(["llama-view", "--font-glyphs", "512"]).unwrap();
        assert_eq!(glyphs.font_glyphs, Some(AttrLayout::Glyphs512));
        let glyphs = parse_args(["llama-view", "--font-glyphs", "auto"]).unwrap();
        assert_eq!(glyphs.font_glyphs, None);
    }

    /// #165: `--segments` keeps the gauge segment; off by default.
    #[test]
    fn segments_flag_is_off_by_default() {
        assert!(!parse_args(["llama-view"]).unwrap().segments);
        assert!(parse_args(["llama-view", "--segments"]).unwrap().segments);
        assert!(HELP.contains("--segments"));
    }

    #[test]
    fn fit_and_tmux_window_flags() {
        let opts = parse_args(["llama-view"]).unwrap();
        assert_eq!(opts.fit, Fit::Crop);
        assert!(!opts.tmux_window_name);
        let opts = parse_args(["llama-view", "--fit", "center", "--tmux-window-name"]).unwrap();
        assert_eq!(opts.fit, Fit::Center);
        assert!(opts.tmux_window_name);
        assert!(parse_args(["llama-view", "--fit", "zoom"]).is_err());
        let tmux = ("TMUX", "/tmp/tmux-1000/default,1234,0");
        assert!(tmux_window_name(&opts, env_of(&[tmux])));
        assert!(!tmux_window_name(&opts, env_of(&[])), "not inside tmux");
        assert!(!tmux_window_name(&opts, env_of(&[("TMUX", "")])));
        let bare = parse_args(["llama-view"]).unwrap();
        assert!(!tmux_window_name(&bare, env_of(&[tmux])), "opt-in only");
        assert!(tmux_window_name(
            &bare,
            env_of(&[tmux, ("LLAMA_VIEW_TMUX_WINDOW", "1")])
        ));
        assert!(!tmux_window_name(
            &bare,
            env_of(&[tmux, ("LLAMA_VIEW_TMUX_WINDOW", "0")])
        ));
        assert!(!tmux_window_name(
            &bare,
            env_of(&[("LLAMA_VIEW_TMUX_WINDOW", "1")])
        ));
    }

    #[test]
    fn help_documents_the_tmux_settings() {
        for needle in [
            "--fit",
            "--colors",
            "--palette",
            "--tmux-window-name",
            "allow-rename on",
            "focus-events on",
            "terminal-features ',*:RGB'",
            "LLAMA_VIEW_COLORS",
            "q or Ctrl-C",
        ] {
            assert!(HELP.contains(needle), "{needle}");
        }
    }

    #[test]
    fn help_documents_kiosk_mode() {
        for needle in [
            "--kiosk",
            "LLAMA_VIEW_KIOSK",
            "exits 0",
            "exits 1",
            "exit 2",
        ] {
            assert!(HELP.contains(needle), "{needle}");
        }
    }

    #[test]
    fn kiosk_flag_and_env() {
        let bare = parse_args(["llama-view"]).unwrap();
        assert!(!bare.kiosk);
        assert!(!kiosk_wanted(&bare, env_of(&[])));

        let flagged = parse_args(["llama-view", "--kiosk"]).unwrap();
        assert!(flagged.kiosk);
        assert!(kiosk_wanted(&flagged, env_of(&[])), "flag alone");

        for value in ["1", "yes", "true", "on"] {
            assert!(
                kiosk_wanted(&bare, env_of(&[("LLAMA_VIEW_KIOSK", value)])),
                "{value}"
            );
        }
        for value in ["0", "no", "false", "off", "2", ""] {
            assert!(
                !kiosk_wanted(&bare, env_of(&[("LLAMA_VIEW_KIOSK", value)])),
                "{value}"
            );
        }
        // The flag wins: it stays on even if the environment disagreed.
        assert!(kiosk_wanted(&flagged, env_of(&[("LLAMA_VIEW_KIOSK", "0")])));
    }

    #[test]
    fn device_and_offset_pan_a_fixture() {
        let opts = parse_args([
            "llama-view",
            "--device",
            "/tmp/fix/vcsa11",
            "--offset-x",
            "4",
            "--offset-y",
            "9",
        ])
        .expect("fixture");
        assert_eq!(opts.offset_x, 4);
        assert_eq!(opts.offset_y, 9);
        let (vcsa, vcs, vcsu) = device_paths(&opts);
        assert_eq!(vcsa, PathBuf::from("/tmp/fix/vcsa11"));
        assert_eq!(vcs.unwrap(), PathBuf::from("/tmp/fix/vcs11"));
        assert_eq!(vcsu.unwrap(), PathBuf::from("/tmp/fix/vcsu11"));
    }
}
