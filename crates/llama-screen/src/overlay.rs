//! Hardened reader for an optional external LBFR0001 1920x1080 overlay frame.
//!
//! The file is opened relative to its parent directory with
//! `O_DIRECTORY | O_NOFOLLOW` followed by `openat(..., O_NOFOLLOW)`. The opened
//! descriptor is checked with `fstat` for a regular, non-world-writable file of
//! exactly [`FRAME_FILE_BYTES`]. Any absence, stale timestamp, future skew,
//! symlink, permission problem, malformed header or wrong size returns `None`
//! or [`OverlayStatus::Inactive`] so the caller can fall back to the built-in
//! telemetry renderer.

use std::io;
use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::time::Duration;

use llama_core::framefile::{
    self, FRAME_FILE_BYTES, FRAME_HEIGHT, FRAME_WIDTH, FrameHeader, HEADER_BYTES, MAGIC,
    decode_dims, is_fresh,
};
use rustix::fs::{FileType, Mode, OFlags, Stat};
use tiny_skia::{Pixmap, PremultipliedColorU8};

/// Maximum timestamp lead accepted from the overlay writer.
const MAX_FUTURE_SKEW_MS: u64 = 5_000;

/// Result of a change-gated overlay frame read.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OverlayStatus {
    /// A new or updated fresh overlay frame was decoded into the target pixmap.
    Updated,
    /// The overlay file is unchanged since the last read and its timestamp is still fresh.
    Unchanged,
    /// No valid fresh overlay frame is available (missing, stale, invalid, or refused).
    Inactive,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct FileSignature {
    dev: u64,
    ino: u64,
    mtime: i64,
    mtime_nsec: u64,
    ctime: i64,
    ctime_nsec: u64,
}

impl FileSignature {
    fn from_stat(stat: &Stat) -> Self {
        Self {
            dev: stat.st_dev,
            ino: stat.st_ino,
            mtime: stat.st_mtime,
            mtime_nsec: stat.st_mtime_nsec,
            ctime: stat.st_ctime,
            ctime_nsec: stat.st_ctime_nsec,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct OverlayKey {
    sig: FileSignature,
    seq: u32,
    unix_ms: u64,
}

/// Reusable reader for one 1920x1080 overlay frame path.
pub struct OverlayReader {
    path: PathBuf,
    stale_after_ms: u64,
    buf: Vec<u8>,
    last_key: Option<OverlayKey>,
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
            last_key: None,
        }
    }

    /// Read one overlay frame into `pixmap` only when the file has changed since
    /// the last valid read.
    ///
    /// When the file's `fstat` signature and 32-byte header match the previous
    /// valid read and the header timestamp is still fresh, this returns
    /// [`OverlayStatus::Unchanged`] without reading the 6.2 MB pixel payload or
    /// re-converting RGB24 to RGBA. Any missing, stale, future-skewed, invalid,
    /// or refused file clears the cached signature and returns
    /// [`OverlayStatus::Inactive`] without modifying `pixmap`.
    pub fn read_into_if_changed(&mut self, pixmap: &mut Pixmap, now_unix_ms: u64) -> OverlayStatus {
        if pixmap.width() != FRAME_WIDTH || pixmap.height() != FRAME_HEIGHT {
            self.last_key = None;
            return OverlayStatus::Inactive;
        }
        let Ok((fd, sig)) = self.open_validated() else {
            self.last_key = None;
            return OverlayStatus::Inactive;
        };
        if read_exact_fd(&fd, &mut self.buf[..HEADER_BYTES]).is_err() {
            self.last_key = None;
            return OverlayStatus::Inactive;
        }
        let Some(header) = validate_header_dims(&self.buf[..HEADER_BYTES]) else {
            self.last_key = None;
            return OverlayStatus::Inactive;
        };
        if !is_fresh(
            header.unix_ms,
            now_unix_ms,
            self.stale_after_ms,
            MAX_FUTURE_SKEW_MS,
        ) {
            self.last_key = None;
            return OverlayStatus::Inactive;
        }

        let key = OverlayKey {
            sig,
            seq: header.seq,
            unix_ms: header.unix_ms,
        };
        if self.last_key == Some(key) {
            return OverlayStatus::Unchanged;
        }

        let Ok(rest_read) = read_to_cap_fd(&fd, &mut self.buf[HEADER_BYTES..]) else {
            self.last_key = None;
            return OverlayStatus::Inactive;
        };
        if HEADER_BYTES + rest_read != FRAME_FILE_BYTES {
            self.last_key = None;
            return OverlayStatus::Inactive;
        }
        let Ok((_, rgb)) = decode_dims(&self.buf[..FRAME_FILE_BYTES], FRAME_WIDTH, FRAME_HEIGHT)
        else {
            self.last_key = None;
            return OverlayStatus::Inactive;
        };
        if !copy_rgb24_into(rgb, pixmap) {
            self.last_key = None;
            return OverlayStatus::Inactive;
        }
        self.last_key = Some(key);
        OverlayStatus::Updated
    }

    /// Read one overlay frame directly into `pixmap`, avoiding a fresh 8.3 MB
    /// allocation each tick. Returns `false` for every refusal condition
    /// (leaving `pixmap` untouched).
    pub fn read_into(&mut self, pixmap: &mut Pixmap, now_unix_ms: u64) -> bool {
        self.last_key = None;
        matches!(
            self.read_into_if_changed(pixmap, now_unix_ms),
            OverlayStatus::Updated
        )
    }

    /// Read one overlay frame. Returns `None` for every refusal condition.
    pub fn read(&mut self, now_unix_ms: u64) -> Option<Pixmap> {
        let mut pixmap = Pixmap::new(FRAME_WIDTH, FRAME_HEIGHT)?;
        self.read_into(&mut pixmap, now_unix_ms).then_some(pixmap)
    }

    fn open_validated(&self) -> io::Result<(OwnedFd, FileSignature)> {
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
        Ok((fd, FileSignature::from_stat(&stat)))
    }
}

fn validate_header_dims(bytes: &[u8]) -> Option<FrameHeader> {
    if bytes.len() != HEADER_BYTES {
        return None;
    }
    if &bytes[0..8] != MAGIC || bytes[20..24] != [0, 0, 0, 0] {
        return None;
    }
    let width = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let height = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    if width != FRAME_WIDTH || height != FRAME_HEIGHT {
        return None;
    }
    let seq = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let unix_ms = u64::from_le_bytes([
        bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
    ]);
    Some(FrameHeader {
        width,
        height,
        seq,
        unix_ms,
    })
}

fn read_exact_fd(fd: &OwnedFd, buf: &mut [u8]) -> io::Result<()> {
    let mut filled = 0_usize;
    while filled < buf.len() {
        match rustix::io::read(fd, &mut buf[filled..]) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short overlay header",
                ));
            }
            Ok(n) => filled += n,
            Err(rustix::io::Errno::INTR) => continue,
            Err(err) => return Err(io::Error::from(err)),
        }
    }
    Ok(())
}

fn read_to_cap_fd(fd: &OwnedFd, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0_usize;
    while filled < buf.len() {
        match rustix::io::read(fd, &mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(rustix::io::Errno::INTR) => continue,
            Err(err) => return Err(io::Error::from(err)),
        }
    }
    Ok(filled)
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
