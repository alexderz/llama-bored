//! Hardened reader for an optional external LBFR0001 1920x1080 overlay frame.
//!
//! The file is opened relative to its parent directory with
//! `O_DIRECTORY | O_NOFOLLOW` followed by `openat(..., O_NOFOLLOW)`. The opened
//! descriptor is checked with `fstat` for a regular, non-world-writable file of
//! exactly [`FRAME_FILE_BYTES`]. Any absence, stale timestamp, future skew,
//! symlink, permission problem, malformed header or wrong size returns `None`
//! so the caller can fall back to the built-in telemetry renderer.

use std::io;
use std::path::PathBuf;
use std::time::Duration;

use llama_core::framefile::{
    self, FRAME_FILE_BYTES, FRAME_HEIGHT, FRAME_WIDTH, decode_dims, is_fresh,
};
use rustix::fs::{FileType, Mode, OFlags};
use tiny_skia::{Pixmap, PremultipliedColorU8};

/// Maximum timestamp lead accepted from the overlay writer.
const MAX_FUTURE_SKEW_MS: u64 = 5_000;

/// Reusable reader for one 1920x1080 overlay frame path.
pub struct OverlayReader {
    path: PathBuf,
    stale_after_ms: u64,
    buf: Vec<u8>,
}

impl OverlayReader {
    /// Create a reader for `path` with the given freshness window.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>, stale_after: Duration) -> Self {
        let stale_after_ms = u64::try_from(stale_after.as_millis()).unwrap_or(u64::MAX);
        Self {
            path: path.into(),
            stale_after_ms,
            buf: vec![0_u8; FRAME_FILE_BYTES + 1],
        }
    }

    /// Read one overlay frame directly into `pixmap`, avoiding a fresh 8.3 MB
    /// allocation each tick. Returns `false` for every refusal condition
    /// (leaving `pixmap` untouched).
    pub fn read_into(&mut self, pixmap: &mut Pixmap, now_unix_ms: u64) -> bool {
        if pixmap.width() != FRAME_WIDTH || pixmap.height() != FRAME_HEIGHT {
            return false;
        }
        let Some(rgb) = self.read_validated(now_unix_ms) else {
            return false;
        };
        copy_rgb24_into(rgb, pixmap)
    }

    /// Read one overlay frame. Returns `None` for every refusal condition.
    pub fn read(&mut self, now_unix_ms: u64) -> Option<Pixmap> {
        let rgb = self.read_validated(now_unix_ms)?;
        let mut pixmap = Pixmap::new(FRAME_WIDTH, FRAME_HEIGHT)?;
        copy_rgb24_into(rgb, &mut pixmap).then_some(pixmap)
    }

    fn read_validated(&mut self, now_unix_ms: u64) -> Option<&[u8]> {
        self.read_bytes().ok()?;
        let (header, rgb) =
            decode_dims(&self.buf[..FRAME_FILE_BYTES], FRAME_WIDTH, FRAME_HEIGHT).ok()?;
        if !is_fresh(
            header.unix_ms,
            now_unix_ms,
            self.stale_after_ms,
            MAX_FUTURE_SKEW_MS,
        ) {
            return None;
        }
        Some(rgb)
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
        if stat.st_size != FRAME_FILE_BYTES as i64 {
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
        if filled != FRAME_FILE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "overlay size changed while reading",
            ));
        }
        Ok(())
    }
}

fn copy_rgb24_into(rgb: &[u8], pixmap: &mut Pixmap) -> bool {
    if rgb.len() != framefile::FRAME_PAYLOAD_BYTES
        || pixmap.width() != FRAME_WIDTH
        || pixmap.height() != FRAME_HEIGHT
    {
        return false;
    }
    for (pixel, chunk) in pixmap.pixels_mut().iter_mut().zip(rgb.as_chunks::<3>().0) {
        let Some(color) = PremultipliedColorU8::from_rgba(chunk[0], chunk[1], chunk[2], 255) else {
            return false;
        };
        *pixel = color;
    }
    true
}
