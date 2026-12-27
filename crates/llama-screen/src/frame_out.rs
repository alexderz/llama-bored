//! Atomic `frame.rgb` publisher and on-demand viewer tracker (`llama-screen` -> `llama-cast`).
//!
//! Converts the 1920x1080 `tiny_skia::Pixmap` (premultiplied RGBA8888, fully opaque)
//! into a 32-byte `llama_core::framefile` header + exact RGB24 pixels and atomically
//! replaces the target file (`O_EXCL | O_NOFOLLOW | 0640` + `renameat`).
//!
//! [`FrameDemand`] watches the parent directory via Linux `inotify` (`IN_OPEN`)
//! so `llama-screen` can pause frame writes when no viewer is reading `frame.rgb`
//! and wake immediately when one opens it.

use std::ffi::CString;
use std::io::{self, Write};
use std::mem::MaybeUninit;
use std::os::fd::{AsFd, OwnedFd};
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use llama_core::framefile::{
    self, FRAME_FILE_BYTES, FRAME_HEIGHT, FRAME_WIDTH, FrameHeader, HEADER_BYTES,
};
use rustix::event::{PollFd, PollFlags, Timespec};
use rustix::fs::inotify::{self, CreateFlags, ReadFlags, WatchFlags};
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

/// Demand watcher for `frame.rgb` backed by Linux `inotify`.
///
/// Watches the target's parent directory for `IN_OPEN` events matching the final
/// filename so atomic `renameat` publishes preserve the watch and writing the
/// `.tmp` sibling never self-triggers demand.
pub struct FrameDemand {
    inotify: Option<OwnedFd>,
    target_name: CString,
    ttl: Duration,
    active_until: Option<Instant>,
    always_active: bool,
}

impl FrameDemand {
    /// Start watching the parent directory of `path` for `IN_OPEN` events on
    /// `path`'s filename, keeping demand active for `ttl` after each open.
    pub fn new(path: &Path, ttl: Duration) -> io::Result<Self> {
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
        let target_name = CString::new(name)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid frame filename"))?;

        let ifd =
            inotify::init(CreateFlags::NONBLOCK | CreateFlags::CLOEXEC).map_err(io::Error::from)?;
        inotify::add_watch(
            &ifd,
            parent,
            WatchFlags::OPEN | WatchFlags::ONLYDIR | WatchFlags::DONT_FOLLOW,
        )
        .map_err(io::Error::from)?;

        Ok(Self {
            inotify: Some(ifd),
            target_name,
            ttl,
            active_until: None,
            always_active: false,
        })
    }

    /// Fallback mode that reports demand as continuously active (used when
    /// on-demand gating is disabled or `inotify` setup fails).
    #[must_use]
    pub fn always_active() -> Self {
        Self {
            inotify: None,
            target_name: CString::default(),
            ttl: Duration::ZERO,
            active_until: None,
            always_active: true,
        }
    }

    /// Drain all pending `inotify` events without blocking.
    ///
    /// Returns `true` if any `IN_OPEN` event matched the watched filename (or if
    /// the kernel event queue overflowed), extending the active lease by `ttl`.
    pub fn poll_events(&mut self, now: Instant) -> bool {
        if self.always_active {
            return false;
        }
        let Some(ref fd) = self.inotify else {
            return false;
        };

        let mut matched = false;
        let mut buf = [MaybeUninit::<u8>::uninit(); 4096];
        let mut reader = inotify::Reader::new(fd.as_fd(), &mut buf);
        loop {
            match reader.next() {
                Ok(ev) => {
                    let flags = ev.events();
                    if flags.contains(ReadFlags::QUEUE_OVERFLOW)
                        || (flags.contains(ReadFlags::OPEN)
                            && ev.file_name() == Some(self.target_name.as_c_str()))
                    {
                        matched = true;
                    }
                }
                Err(rustix::io::Errno::AGAIN) => break,
                Err(rustix::io::Errno::INTR) => continue,
                Err(_) => break,
            }
        }
        if matched {
            self.active_until = now.checked_add(self.ttl);
        }
        matched
    }

    /// `true` when demand gating is disabled or a viewer opened the frame file
    /// within the configured TTL window.
    #[must_use]
    pub fn is_active(&self, now: Instant) -> bool {
        self.always_active || self.active_until.is_some_and(|until| now < until)
    }

    /// Wait up to `timeout` for a viewer to open the watched frame file.
    ///
    /// Uses `poll(2)` on the `inotify` descriptor so an idle loop wakes in
    /// under 1 ms on `IN_OPEN` while ignoring unrelated directory opens (such
    /// as `.tmp` writes). Returns `true` if a matching demand event arrived.
    pub fn wait_or_sleep(&mut self, timeout: Duration, now: Instant) -> bool {
        if self.poll_events(now) {
            return true;
        }
        if timeout.is_zero() {
            return false;
        }
        if self.always_active || self.inotify.is_none() {
            std::thread::sleep(timeout);
            return false;
        }

        let Some(deadline) = now.checked_add(timeout) else {
            std::thread::sleep(timeout);
            return false;
        };

        loop {
            let current = Instant::now();
            let Some(rem) = deadline.checked_duration_since(current) else {
                return false;
            };
            if rem.is_zero() {
                return false;
            }
            let ts = Timespec {
                tv_sec: i64::try_from(rem.as_secs()).unwrap_or(i64::MAX),
                tv_nsec: i64::from(rem.subsec_nanos()),
            };
            let poll_res = {
                let Some(ref fd) = self.inotify else {
                    std::thread::sleep(rem);
                    return false;
                };
                let mut fds = [PollFd::new(fd, PollFlags::IN)];
                rustix::event::poll(&mut fds, Some(&ts))
            };
            match poll_res {
                Ok(0) => return false,
                Ok(_) => {
                    if self.poll_events(Instant::now()) {
                        return true;
                    }
                }
                Err(rustix::io::Errno::INTR) => continue,
                Err(_) => {
                    if let Some(left) = deadline.checked_duration_since(Instant::now()) {
                        std::thread::sleep(left);
                    }
                    return false;
                }
            }
        }
    }
}
