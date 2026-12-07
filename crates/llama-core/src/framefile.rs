//! Raw 1920x1080 RGB24 frame wire format (`llama-screen` -> `llama-cast`).
//!
//! Fixed 32-byte little-endian header followed by `width * height * 3` RGB24
//! pixel bytes. `llama-cast` reads this directly with zero image/font crates,
//! preserving its S18 dependency fence while streaming the rounded-corner HD
//! dashboard to TVs.

use thiserror::Error;

/// Default path where `llama-screen` atomically publishes the latest RGB24 frame.
pub const FRAME_PATH: &str = "/run/llama-screen/frame.rgb";
/// Magic prefix identifying version 1 of the raw frame file.
pub const MAGIC: &[u8; 8] = b"LBFR0001";
/// Header length in bytes.
pub const HEADER_BYTES: usize = 32;
/// Standard HD frame dimensions.
pub const FRAME_WIDTH: u32 = 1920;
pub const FRAME_HEIGHT: u32 = 1080;
/// Exact payload length for a 1920x1080 RGB24 frame.
pub const FRAME_PAYLOAD_BYTES: usize = (FRAME_WIDTH as usize) * (FRAME_HEIGHT as usize) * 3;
/// Exact total file size for a 1920x1080 RGB24 frame.
pub const FRAME_FILE_BYTES: usize = HEADER_BYTES + FRAME_PAYLOAD_BYTES;

/// Parsed frame header.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FrameHeader {
    pub width: u32,
    pub height: u32,
    pub seq: u32,
    pub unix_ms: u64,
}

/// Why a raw frame file was rejected.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum FrameError {
    #[error("frame file is shorter than its header")]
    Short,
    #[error("frame file magic does not match")]
    Magic,
    #[error("frame dimensions are not 1920x1080")]
    Dimensions,
    #[error("frame byte count does not match dimensions")]
    Length,
}

/// Encode a 32-byte frame header.
#[must_use]
pub fn encode_header(header: FrameHeader) -> [u8; HEADER_BYTES] {
    let mut out = [0u8; HEADER_BYTES];
    out[0..8].copy_from_slice(MAGIC);
    out[8..12].copy_from_slice(&header.width.to_le_bytes());
    out[12..16].copy_from_slice(&header.height.to_le_bytes());
    out[16..20].copy_from_slice(&header.seq.to_le_bytes());
    out[20..24].copy_from_slice(&0u32.to_le_bytes());
    out[24..32].copy_from_slice(&header.unix_ms.to_le_bytes());
    out
}

/// Validate a complete frame buffer and return its header and RGB24 pixel slice.
pub fn decode(bytes: &[u8]) -> Result<(FrameHeader, &[u8]), FrameError> {
    if bytes.len() < HEADER_BYTES {
        return Err(FrameError::Short);
    }
    if &bytes[0..8] != MAGIC {
        return Err(FrameError::Magic);
    }
    let width = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let height = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let seq = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let unix_ms = u64::from_le_bytes([
        bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
    ]);
    if width != FRAME_WIDTH || height != FRAME_HEIGHT {
        return Err(FrameError::Dimensions);
    }
    if bytes.len() != FRAME_FILE_BYTES {
        return Err(FrameError::Length);
    }
    Ok((
        FrameHeader {
            width,
            height,
            seq,
            unix_ms,
        },
        &bytes[HEADER_BYTES..],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_and_payload_roundtrip() {
        let hdr = FrameHeader {
            width: FRAME_WIDTH,
            height: FRAME_HEIGHT,
            seq: 99,
            unix_ms: 1_796_602_261_200,
        };
        let mut buf = vec![0u8; FRAME_FILE_BYTES];
        buf[..HEADER_BYTES].copy_from_slice(&encode_header(hdr));
        buf[HEADER_BYTES] = 0xAB;
        let (parsed, pixels) = decode(&buf).expect("decode");
        assert_eq!(parsed, hdr);
        assert_eq!(pixels.len(), FRAME_PAYLOAD_BYTES);
        assert_eq!(pixels[0], 0xAB);
    }

    #[test]
    fn rejects_bad_magic_and_short_file() {
        assert_eq!(decode(&[0u8; 16]), Err(FrameError::Short));
        let mut buf = vec![0u8; FRAME_FILE_BYTES];
        buf[0..8].copy_from_slice(b"BADMAGIC");
        assert_eq!(decode(&buf), Err(FrameError::Magic));
    }
}
