//! Hardened reader for the optional external 320x320 LCD overlay frame.
//!
//! Opens the parent directory with `O_DIRECTORY | O_NOFOLLOW` and the frame
//! with `openat(..., O_NOFOLLOW)`. The opened descriptor must be a regular,
//! non-world-writable file of exactly [`KRAKEN_FILE_BYTES`]. Any refusal
//! returns `None` so the service keeps drawing its built-in dial.

use std::io;
use std::path::PathBuf;
use std::time::Duration;

use llama_core::framefile::{
    KRAKEN_FILE_BYTES, KRAKEN_HEIGHT, KRAKEN_WIDTH, decode_dims, is_fresh,
};
use rustix::fs::{FileType, Mode, OFlags};

use crate::render::Frame;

/// Maximum timestamp lead accepted from the overlay writer.
const MAX_FUTURE_SKEW_MS: u64 = 5_000;

/// One validated external overlay frame with its writer sequence.
pub struct OverlayFrame {
    /// Frame with the circular disc mask already applied.
    pub frame: Frame,
    /// Writer sequence number for change-mode detection.
    pub seq: u32,
}

/// Reusable reader for one 320x320 overlay frame path.
pub struct OverlayReader {
    path: PathBuf,
    stale_after_ms: u64,
    buf: Vec<u8>,
}

impl OverlayReader {
    /// Production reader using the compile-time overlay path.
    #[must_use]
    pub fn open(stale_after: Duration) -> Self {
        Self::new(llama_core::framefile::KRAKEN_OVERLAY_PATH, stale_after)
    }

    /// `path` is the overlay frame file. Tests pass a scratch path.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>, stale_after: Duration) -> Self {
        let stale_after_ms = u64::try_from(stale_after.as_millis()).unwrap_or(u64::MAX);
        Self {
            path: path.into(),
            stale_after_ms,
            buf: vec![0_u8; KRAKEN_FILE_BYTES + 1],
        }
    }

    /// Read one overlay frame. Returns `None` for every refusal condition.
    pub fn read(&mut self, now_unix_ms: u64) -> Option<OverlayFrame> {
        self.read_bytes().ok()?;
        let (header, rgb) =
            decode_dims(&self.buf[..KRAKEN_FILE_BYTES], KRAKEN_WIDTH, KRAKEN_HEIGHT).ok()?;
        if !is_fresh(
            header.unix_ms,
            now_unix_ms,
            self.stale_after_ms,
            MAX_FUTURE_SKEW_MS,
        ) {
            return None;
        }
        let frame = Frame::from_rgb24(rgb)?;
        Some(OverlayFrame {
            frame,
            seq: header.seq,
        })
    }

    fn read_bytes(&mut self) -> io::Result<()> {
        let parent = self.path.parent().filter(|p| !p.as_os_str().is_empty());
        let name = self
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid overlay path"))?;
        let parent = parent.ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "overlay path has no parent")
        })?;
        let dir = rustix::fs::open(
            parent,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(io::Error::from)?;
        let fd = rustix::fs::openat(
            &dir,
            name,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NOCTTY | OFlags::CLOEXEC | OFlags::NONBLOCK,
            Mode::empty(),
        )
        .map_err(io::Error::from)?;
        let stat = rustix::fs::fstat(&fd).map_err(io::Error::from)?;
        if !FileType::from_raw_mode(stat.st_mode).is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "overlay is not a regular file",
            ));
        }
        if stat.st_mode & 0o002 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "overlay is world-writable",
            ));
        }
        if stat.st_size != KRAKEN_FILE_BYTES as i64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "overlay has wrong size",
            ));
        }
        let mut filled = 0_usize;
        while filled < self.buf.len() {
            match rustix::io::read(&fd, &mut self.buf[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(err) if err == rustix::io::Errno::INTR => continue,
                Err(err) => return Err(io::Error::from(err)),
            }
        }
        if filled != KRAKEN_FILE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "overlay size changed while reading",
            ));
        }
        Ok(())
    }
}
