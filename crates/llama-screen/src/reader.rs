//! Safe, bounded, `O_NOFOLLOW | O_NONBLOCK` readers for `snapshot.json` and `dash.json`.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use llama_core::dash::{self, DASH_MAX_BYTES, DashState};
use llama_core::wire::{self, MAX_BYTES, WireSnapshot};
use rustix::fs::{FileType, Mode, OFlags};

fn read_regular_capped(path: &Path, cap: usize) -> io::Result<Vec<u8>> {
    let fd = rustix::fs::open(
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NOCTTY | OFlags::CLOEXEC | OFlags::NONBLOCK,
        Mode::empty(),
    )?;
    let stat = rustix::fs::fstat(&fd)?;
    if !FileType::from_raw_mode(stat.st_mode).is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a regular file",
        ));
    }
    let mut out = Vec::new();
    let limit = u64::try_from(cap).unwrap_or(u64::MAX).saturating_add(1);
    File::from(fd).take(limit).read_to_end(&mut out)?;
    if out.len() > cap {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} exceeds {cap} bytes", path.display()),
        ));
    }
    Ok(out)
}

/// Read and validate `snapshot.json`.
pub fn read_snapshot(path: &Path) -> io::Result<WireSnapshot> {
    let bytes = read_regular_capped(path, MAX_BYTES)?;
    wire::parse_validated(&bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// Read and validate `dash.json`.
pub fn read_dash(path: &Path) -> io::Result<DashState> {
    let bytes = read_regular_capped(path, DASH_MAX_BYTES)?;
    dash::parse_validated(&bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}
