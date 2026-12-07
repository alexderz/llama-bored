//! The dash source: llama-watch's content-free `snapshot.json` and
//! `dash.json`, read through one bounded, no-follow descriptor. There are no
//! file writes here.
//!
//! Default search: `/run/llama-watch-grid` first (setgid `2750
//! llama-watch:llama-view`, so `ssh -t host llama-view` needs no extra
//! privilege), then `/run/llama-watch` for a local account. An explicit
//! `--snapshot` or `--dash` path is used as given, with no fallback.

use std::io;
use std::os::fd::OwnedFd;
use std::path::Path;

use llama_core::dash::{self, DASH_MAX_BYTES, DashState};
use llama_core::wire::{self, MAX_BYTES, WireSnapshot};

use crate::gridsrc::STALE_AFTER_MS;

/// Snapshot in the group-readable view directory.
pub const GRID_SNAPSHOT_PATH: &str = "/run/llama-watch-grid/snapshot.json";
/// Dashboard telemetry in the group-readable view directory.
pub const GRID_DASH_PATH: &str = "/run/llama-watch-grid/dash.json";
/// Snapshot in llama-watch's own directory.
pub const WATCH_SNAPSHOT_PATH: &str = "/run/llama-watch/snapshot.json";
/// Dashboard telemetry in llama-watch's own directory.
pub const WATCH_DASH_PATH: &str = "/run/llama-watch/dash.json";

const SNAPSHOT_CANDIDATES: [&str; 2] = [GRID_SNAPSHOT_PATH, WATCH_SNAPSHOT_PATH];
const DASH_CANDIDATES: [&str; 2] = [GRID_DASH_PATH, WATCH_DASH_PATH];

/// Read and validate a snapshot. With `explicit`, that exact path is the
/// only candidate. Without it, the grid directory is tried first, then
/// llama-watch's own. A missing or invalid first candidate falls back.
pub fn read_snapshot(explicit: Option<&Path>) -> io::Result<WireSnapshot> {
    match explicit {
        Some(path) => read_one_snapshot(path),
        None => first_ok(&SNAPSHOT_CANDIDATES, read_one_snapshot),
    }
}

/// [`read_snapshot`] over an explicit candidate list, first valid wins.
/// Tests use this to prove the grid-then-watch fallback without `/run`.
pub fn read_snapshot_from(paths: &[&Path]) -> io::Result<WireSnapshot> {
    let mut first_error = None;
    for path in paths {
        match read_one_snapshot(path) {
            Ok(value) => return Ok(value),
            Err(err) => {
                first_error.get_or_insert(err);
            }
        }
    }
    Err(first_error
        .unwrap_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no snapshot candidate")))
}

/// Read and validate dashboard telemetry, with the same search and fallback
/// as [`read_snapshot`].
pub fn read_dash(explicit: Option<&Path>) -> io::Result<DashState> {
    match explicit {
        Some(path) => read_one_dash(path),
        None => first_ok(&DASH_CANDIDATES, read_one_dash),
    }
}

/// [`read_dash`] over an explicit candidate list, first valid wins.
pub fn read_dash_from(paths: &[&Path]) -> io::Result<DashState> {
    let mut first_error = None;
    for path in paths {
        match read_one_dash(path) {
            Ok(value) => return Ok(value),
            Err(err) => {
                first_error.get_or_insert(err);
            }
        }
    }
    Err(first_error
        .unwrap_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no dashboard candidate")))
}

fn first_ok<T>(candidates: &[&str], read: impl Fn(&Path) -> io::Result<T>) -> io::Result<T> {
    let mut first_error = None;
    for candidate in candidates {
        match read(Path::new(candidate)) {
            Ok(value) => return Ok(value),
            Err(err) => {
                first_error.get_or_insert(err);
            }
        }
    }
    Err(first_error.unwrap_or_else(|| {
        io::Error::new(io::ErrorKind::NotFound, "no dashboard telemetry candidate")
    }))
}

fn read_one_snapshot(path: &Path) -> io::Result<WireSnapshot> {
    let bytes = read_bounded(path, MAX_BYTES)?;
    wire::parse_validated(&bytes).map_err(|err| invalid(path, err.to_string()))
}

fn read_one_dash(path: &Path) -> io::Result<DashState> {
    let bytes = read_bounded(path, DASH_MAX_BYTES)?;
    dash::parse_validated(&bytes).map_err(|err| invalid(path, err.to_string()))
}

/// Open `path` without following a symlink and without blocking on a FIFO,
/// require a regular file, cap it at `cap` bytes, and return the bytes.
pub fn read_bounded(path: &Path, cap: usize) -> io::Result<Vec<u8>> {
    let fd: OwnedFd = rustix::fs::open(
        path,
        rustix::fs::OFlags::RDONLY
            | rustix::fs::OFlags::NOFOLLOW
            | rustix::fs::OFlags::NOCTTY
            | rustix::fs::OFlags::CLOEXEC
            | rustix::fs::OFlags::NONBLOCK,
        rustix::fs::Mode::empty(),
    )
    .map_err(|err| {
        io::Error::new(
            io::Error::from(err).kind(),
            format!("opening {}: {err}", path.display()),
        )
    })?;
    let stat = rustix::fs::fstat(&fd).map_err(|err| invalid(path, format!("fstat {err}")))?;
    if !rustix::fs::FileType::from_raw_mode(stat.st_mode).is_file() {
        return Err(invalid(path, "not a regular file".to_string()));
    }
    let cap_i64 = i64::try_from(cap).unwrap_or(i64::MAX);
    if stat.st_size < 0 || stat.st_size > cap_i64 {
        return Err(invalid(
            path,
            format!("larger than {cap} bytes ({} on disk)", stat.st_size),
        ));
    }
    let mut buf = vec![0_u8; cap.saturating_add(1)];
    let mut filled = 0_usize;
    while filled < buf.len() {
        match rustix::io::read(&fd, &mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(rustix::io::Errno::INTR) => continue,
            Err(err) => return Err(invalid(path, format!("read {err}"))),
        }
    }
    if filled > cap {
        return Err(invalid(path, format!("larger than {cap} bytes")));
    }
    buf.truncate(filled);
    Ok(buf)
}

/// Whole seconds since the snapshot was written when that is over
/// [`STALE_AFTER_MS`], else `None`. A future stamp (clock skew) is not stale.
pub fn snapshot_stale_secs(snapshot: &WireSnapshot, now_ms: u64) -> Option<u64> {
    let age = now_ms.saturating_sub(snapshot.t_wall_ms);
    (age > STALE_AFTER_MS).then_some(age / 1000)
}

fn invalid(path: &Path, reason: String) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("{}: {reason}", path.display()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_after_five_seconds_and_never_for_the_future() {
        let mut snap = WireSnapshot {
            schema: wire::SCHEMA,
            ..default_snapshot()
        };
        snap.t_wall_ms = 10_000;
        assert_eq!(snapshot_stale_secs(&snap, 10_000), None);
        assert_eq!(snapshot_stale_secs(&snap, 15_000), None, "exactly 5 s");
        assert_eq!(snapshot_stale_secs(&snap, 15_001), Some(5));
        assert_eq!(snapshot_stale_secs(&snap, 5_000), None, "future stamp");
    }

    fn default_snapshot() -> WireSnapshot {
        WireSnapshot {
            schema: wire::SCHEMA,
            run_id: 1,
            seq: 1,
            t_mono_ns: 0,
            t_wall_ms: 0,
            host: llama_core::wire::Host::default(),
            gpus: Vec::new(),
            ai: llama_core::wire::Ai {
                state: llama_core::wire::AiWire::Down,
                models: Vec::new(),
            },
            tokens: llama_core::wire::Tokens {
                decoded_total: None,
                prompt_total: None,
            },
            fans: Vec::new(),
            fan_rows: Vec::new(),
            temps: Vec::new(),
            sources: None,
            suspected_loads: Vec::new(),
        }
    }
}
