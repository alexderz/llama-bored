#![forbid(unsafe_code)]

mod cli;
mod color;
mod dash_render;
mod dash_src;
mod gridsrc;
mod input;
mod kiosk;
mod pane;
mod render;
mod screen;
mod session;

pub use cli::{
    CliError, ColorSettings, HELP, Options, SourceKind, color_settings, device_paths, kiosk_wanted,
    parse_args, source_kind, tmux_window_name as tmux_window_wanted,
};

pub use color::{ColorChoice, ColorMode, SgrTable, nearest_xterm256, xterm256_rgb};
pub use dash_render::{heat_readout_color, render_dash};
pub use dash_src::{
    GRID_DASH_PATH, GRID_SNAPSHOT_PATH, WATCH_DASH_PATH, WATCH_SNAPSHOT_PATH, read_bounded,
    read_dash, read_dash_from, read_snapshot, read_snapshot_from, snapshot_stale_secs,
};
pub use gridsrc::{STALE_AFTER_MS, load_grid, now_unix_ms, screen_of, stale_secs};
pub use input::{RawInput, Wait, raw, restored, wait_input};
pub use kiosk::{RETRY_PERIOD, SourceWatch, source_name, wants_focus_reports};
pub use llama_core::palette::Palette;
pub use pane::{
    Fit, HOST_CAP, InputEvent, InputParser, MODEL_CAP, Titler, frame_period, header_engine,
    header_model, osc_title, place, sanitize, title_text, tmux_window_name,
};
pub use render::{ENTER, FOCUS_ON, RESTORE, Renderer, SYNC_BEGIN, SYNC_END, TermGuard, crop};
pub use screen::{
    AttrLayout, Cell, Color, DecodeError, MAX_VCSA_BYTES, Screen, decode_screen,
    decode_screen_with, detect_layout, vcsa_geometry, vga_attr, vga_attr_512,
};
pub use session::{Next, Session};
