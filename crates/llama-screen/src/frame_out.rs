//! Atomic `frame.rgb` publisher (`llama-screen` -> `llama-cast`).
//!
//! Converts the 1920x1080 `tiny_skia::Pixmap` (premultiplied RGBA8888, fully opaque)
//! into a 32-byte `llama_core::framefile` header + exact RGB24 pixels and atomically
//! replaces the target file (`O_EXCL | O_NOFOLLOW | 0640` + `renameat`).

use std::io::{self, Write};
use std::os::fd::OwnedFd;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use llama_core::framefile::{
    self, FRAME_FILE_BYTES, FRAME_HEIGHT, FRAME_WIDTH, FrameHeader, HEADER_BYTES,
};
use rustix::fs::{AtFlags, Mode, OFlags};
use tiny_skia::Pixmap;

/// Publishes atomic 1920x1080 RGB24 frames into one directory.
pub struct FramePublisher {
    dir: OwnedFd,
    final_name: String,
    tmp_name: String,
    seq: u32,
    buf: Vec<u8>,
}

impl FramePublisher {
    /// Open the parent directory of `path` with `O_DIRECTORY | O_NOFOLLOW`.
    pub fn open(path: &Path) -> io::Result<Self> {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "frame path has no parent")
            })?;
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid frame filename"))?;
        let dir = rustix::fs::open(
            parent,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )?;
        Ok(Self {
            dir,
            final_name: name.to_owned(),
            tmp_name: format!("{name}.tmp"),
            seq: 0,
            buf: vec![0u8; FRAME_FILE_BYTES],
        })
    }

    /// Encode `pixmap` (must be 1920x1080) and atomically replace the frame file.
    pub fn publish(&mut self, pixmap: &Pixmap) -> io::Result<()> {
        if pixmap.width() != FRAME_WIDTH || pixmap.height() != FRAME_HEIGHT {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "pixmap must be 1920x1080",
            ));
        }
        self.seq = self.seq.wrapping_add(1);
        let unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
        let hdr = framefile::encode_header(FrameHeader {
            width: FRAME_WIDTH,
            height: FRAME_HEIGHT,
            seq: self.seq,
            unix_ms,
        });
        self.buf[..HEADER_BYTES].copy_from_slice(&hdr);

        let src = pixmap.data();
        let dst = &mut self.buf[HEADER_BYTES..];
        for (px, out) in src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<3>().0.iter_mut())
        {
            out[0] = px[0];
            out[1] = px[1];
            out[2] = px[2];
        }

        match rustix::fs::unlinkat(&self.dir, &self.tmp_name, AtFlags::empty()) {
            Ok(()) => {}
            Err(rustix::io::Errno::NOENT) => {}
            Err(err) => return Err(io::Error::from(err)),
        }
        let mode = Mode::from_raw_mode(0o640);
        let fd = rustix::fs::openat(
            &self.dir,
            &self.tmp_name,
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            mode,
        )?;
        rustix::fs::fchmod(&fd, mode)?;
        let mut file = std::fs::File::from(fd);
        file.write_all(&self.buf)?;
        drop(file);
        rustix::fs::renameat(&self.dir, &self.tmp_name, &self.dir, &self.final_name)?;
        Ok(())
    }
}
