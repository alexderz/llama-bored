//! Pure-CPU Linux DRM/KMS dumb-buffer scanout (0% GPU compute, 0 MB extra VRAM).
//!
//! Opens a `/dev/dri/cardN` node (explicit or auto-discovered connected HDMI/DP
//! connector), creates a double-buffered XRGB8888 dumb framebuffer at the display's
//! preferred mode (1920x1080), copies CPU-rendered pixels straight into the dumb
//! buffer, and scans out via `set_crtc`.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::{AsFd, BorrowedFd};
use std::path::{Path, PathBuf};

use drm::Device as BasicDevice;
use drm::buffer::{Buffer, DrmFourcc};
use drm::control::dumbbuffer::DumbBuffer;
use drm::control::{Device as ControlDevice, Mode, connector, crtc, framebuffer, property};
use tiny_skia::Pixmap;

struct Card(File);

impl AsFd for Card {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }
}

impl BasicDevice for Card {}
impl ControlDevice for Card {}

/// Live presence and power state of the opened DRM connector.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConnectorStatus {
    /// Connector is physically connected and DPMS is on (or DPMS is not exposed).
    Active,
    /// Connector is physically connected, but DPMS is standby, suspend, or off.
    Asleep,
    /// Connector is disconnected or no longer queryable.
    Disconnected,
}

/// Live DRM dumb-buffer scanout target.
pub struct DrmDisplay {
    card: Card,
    crtc: crtc::Handle,
    connector: connector::Handle,
    dpms_prop: Option<property::Handle>,
    mode: Mode,
    width: u32,
    height: u32,
    buffers: [(DumbBuffer, framebuffer::Handle); 2],
    front: usize,
    /// Saved original CRTC so exit restores the console cleanly when possible.
    saved_crtc: Option<crtc::Info>,
}

impl DrmDisplay {
    /// Open `explicit_card` or scan `/dev/dri/card0..=card7` for the first connected output.
    pub fn open(explicit_card: Option<&Path>) -> io::Result<Self> {
        let candidates: Vec<PathBuf> = match explicit_card {
            Some(p) => vec![p.to_path_buf()],
            None => (0..8)
                .map(|n| PathBuf::from(format!("/dev/dri/card{n}")))
                .filter(|p| p.exists())
                .collect(),
        };
        let mut last_err = io::Error::new(io::ErrorKind::NotFound, "no connected DRM display");
        for path in candidates {
            match Self::try_open_card(&path) {
                Ok(disp) => return Ok(disp),
                Err(err) => last_err = err,
            }
        }
        Err(last_err)
    }

    fn try_open_card(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        let card = Card(file);
        let res = card.resource_handles()?;

        let mut chosen = None;
        for &conn_h in res.connectors() {
            let Ok(info) = card.get_connector(conn_h, false) else {
                continue;
            };
            if info.state() != connector::State::Connected || info.modes().is_empty() {
                continue;
            }
            // Prefer a 1920x1080 mode, else the first (preferred) mode.
            let mode = info
                .modes()
                .iter()
                .copied()
                .find(|m| m.size() == (1920, 1080))
                .unwrap_or(info.modes()[0]);

            // Resolve an encoder + CRTC (current first, else any compatible CRTC).
            let crtc_h = info
                .current_encoder()
                .and_then(|enc| card.get_encoder(enc).ok())
                .and_then(|enc| enc.crtc())
                .or_else(|| {
                    info.encoders().iter().find_map(|&enc_h| {
                        let enc = card.get_encoder(enc_h).ok()?;
                        res.filter_crtcs(enc.possible_crtcs()).into_iter().next()
                    })
                });
            if let Some(crtc_h) = crtc_h {
                chosen = Some((conn_h, crtc_h, mode));
                break;
            }
        }

        let Some((connector, crtc, mode)) = chosen else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "{}: no connected display with a usable CRTC",
                    path.display()
                ),
            ));
        };

        let dpms_prop = card.get_properties(connector).ok().and_then(|props| {
            props.iter().find_map(|(&prop_h, _)| {
                let info = card.get_property(prop_h).ok()?;
                (info.name().to_bytes() == b"DPMS").then_some(prop_h)
            })
        });

        let (w, h) = mode.size();
        let width = u32::from(w);
        let height = u32::from(h);
        let saved_crtc = card.get_crtc(crtc).ok();

        let db0 = card.create_dumb_buffer((width, height), DrmFourcc::Xrgb8888, 32)?;
        let fb0 = card.add_framebuffer(&db0, 24, 32)?;
        let db1 = card.create_dumb_buffer((width, height), DrmFourcc::Xrgb8888, 32)?;
        let fb1 = card.add_framebuffer(&db1, 24, 32)?;

        Ok(Self {
            card,
            crtc,
            connector,
            dpms_prop,
            mode,
            width,
            height,
            buffers: [(db0, fb0), (db1, fb1)],
            front: 0,
            saved_crtc,
        })
    }

    /// Blit a 1920x1080 RGBA `Pixmap` into the back dumb buffer (centering/clipping if
    /// the monitor mode differs) and present it to the display.
    pub fn present(&mut self, pixmap: &Pixmap) -> io::Result<()> {
        let back = 1 - self.front;
        let (ref mut db, fb) = self.buffers[back];
        let pitch = db.pitch() as usize;
        let dst_w = self.width as usize;
        let dst_h = self.height as usize;
        let src_w = pixmap.width() as usize;
        let src_h = pixmap.height() as usize;
        let src = pixmap.data();

        {
            let mut mapping = self.card.map_dumb_buffer(db)?;
            let out = mapping.as_mut();
            let copy_w = dst_w.min(src_w);
            let copy_h = dst_h.min(src_h);
            let off_x = dst_w.saturating_sub(copy_w) / 2;
            let off_y = dst_h.saturating_sub(copy_h) / 2;

            if dst_w != src_w || dst_h != src_h {
                out.fill(0);
            }
            for y in 0..copy_h {
                let src_row = &src[y * src_w * 4..(y * src_w + copy_w) * 4];
                let row_start = (y + off_y) * pitch + off_x * 4;
                let dst_row = &mut out[row_start..row_start + copy_w * 4];
                // tiny_skia RGBA -> little-endian XRGB8888 (bytes: B, G, R, 0xFF)
                for (s, d) in src_row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
                {
                    d[0] = s[2];
                    d[1] = s[1];
                    d[2] = s[0];
                    d[3] = 0xFF;
                }
            }
        }

        self.card.set_crtc(
            self.crtc,
            Some(fb),
            (0, 0),
            &[self.connector],
            Some(self.mode),
        )?;
        let _ = self.card.dirty_framebuffer(fb, &[]);
        self.front = back;
        Ok(())
    }

    /// Query cached kernel connector presence and DPMS power level via DRM ioctls.
    ///
    /// Uses `force_probe = false` so this never stalls on DDC/I2C probing.
    #[must_use]
    pub fn connector_status(&self) -> ConnectorStatus {
        let Ok(info) = self.card.get_connector(self.connector, false) else {
            return ConnectorStatus::Disconnected;
        };
        if info.state() != connector::State::Connected {
            return ConnectorStatus::Disconnected;
        }
        if let Some(dpms_h) = self.dpms_prop
            && let Ok(props) = self.card.get_properties(self.connector)
            && let Some((_, &val)) = props.iter().find(|&(&h, _)| h == dpms_h)
            && val != 0
        {
            return ConnectorStatus::Asleep;
        }
        ConnectorStatus::Active
    }

    #[must_use]
    pub fn resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

impl Drop for DrmDisplay {
    fn drop(&mut self) {
        if let Some(saved) = self.saved_crtc {
            let _ = self.card.set_crtc(
                self.crtc,
                saved.framebuffer(),
                saved.position(),
                &[self.connector],
                saved.mode(),
            );
        }
        for (db, fb) in self.buffers {
            let _ = self.card.destroy_framebuffer(fb);
            let _ = self.card.destroy_dumb_buffer(db);
        }
    }
}
