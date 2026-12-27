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

/// Directory for optional external overlay frame files.
pub const OVERLAY_DIR: &str = "/run/llama-bored-overlay";
/// Optional external 1920x1080 overlay frame used by `llama-screen`.
pub const SCREEN_OVERLAY_PATH: &str = "/run/llama-bored-overlay/screen.rgb";
/// Optional external 320x320 overlay frame used by `kraken-lcd`.
pub const KRAKEN_OVERLAY_PATH: &str = "/run/llama-bored-overlay/kraken.rgb";
/// Width of the square LCD overlay frame.
pub const KRAKEN_WIDTH: u32 = 320;
/// Height of the square LCD overlay frame.
pub const KRAKEN_HEIGHT: u32 = 320;
/// Exact RGB24 payload length for a 320x320 frame.
pub const KRAKEN_PAYLOAD_BYTES: usize = (KRAKEN_WIDTH as usize) * (KRAKEN_HEIGHT as usize) * 3;
/// Exact total file size for a 320x320 RGB24 frame.
pub const KRAKEN_FILE_BYTES: usize = HEADER_BYTES + KRAKEN_PAYLOAD_BYTES;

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
    #[error("frame dimensions do not match expected size")]
    Dimensions,
    #[error("frame header reserved bytes are not zero")]
    Flags,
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
///
/// Requires 1920x1080 dimensions; callers that need another fixed size use [`decode_dims`].
pub fn decode(bytes: &[u8]) -> Result<(FrameHeader, &[u8]), FrameError> {
    decode_dims(bytes, FRAME_WIDTH, FRAME_HEIGHT)
}

/// Validate a complete frame buffer with expected dimensions and return its
/// header and RGB24 pixel slice.
pub fn decode_dims(
    bytes: &[u8],
    expected_width: u32,
    expected_height: u32,
) -> Result<(FrameHeader, &[u8]), FrameError> {
    if bytes.len() < HEADER_BYTES {
        return Err(FrameError::Short);
    }
    if &bytes[0..8] != MAGIC {
        return Err(FrameError::Magic);
    }
    if bytes[20..24] != [0, 0, 0, 0] {
        return Err(FrameError::Flags);
    }
    let width = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let height = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let seq = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let unix_ms = u64::from_le_bytes([
        bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
    ]);
    if width != expected_width || height != expected_height {
        return Err(FrameError::Dimensions);
    }
    let payload_bytes = usize::try_from(expected_width)
        .ok()
        .and_then(|w| {
            usize::try_from(expected_height)
                .ok()
                .and_then(|h| w.checked_mul(h))
        })
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or(FrameError::Dimensions)?;
    let file_bytes = HEADER_BYTES
        .checked_add(payload_bytes)
        .ok_or(FrameError::Dimensions)?;
    if bytes.len() != file_bytes {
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

/// `true` when a frame timestamp is fresh relative to `now_unix_ms`.
///
/// A zero timestamp is never fresh. Timestamps more than `max_future_skew_ms`
/// ahead of `now_unix_ms` are rejected; older timestamps are fresh through
/// `stale_after_ms`.
#[must_use]
pub fn is_fresh(
    unix_ms: u64,
    now_unix_ms: u64,
    stale_after_ms: u64,
    max_future_skew_ms: u64,
) -> bool {
    unix_ms > 0
        && unix_ms <= now_unix_ms.saturating_add(max_future_skew_ms)
        && now_unix_ms.saturating_sub(unix_ms) <= stale_after_ms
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

    fn encode_frame(width: u32, height: u32, seq: u32, unix_ms: u64) -> Vec<u8> {
        let mut buf = vec![0u8; HEADER_BYTES + (width as usize) * (height as usize) * 3];
        buf[..HEADER_BYTES].copy_from_slice(&encode_header(FrameHeader {
            width,
            height,
            seq,
            unix_ms,
        }));
        buf
    }

    #[test]
    fn decodes_kraken_320_square_frame() {
        let mut buf = encode_frame(KRAKEN_WIDTH, KRAKEN_HEIGHT, 7, 1234);
        assert_eq!(buf.len(), KRAKEN_FILE_BYTES);
        buf[HEADER_BYTES + KRAKEN_PAYLOAD_BYTES - 1] = 0x5A;
        let (hdr, pixels) = decode_dims(&buf, KRAKEN_WIDTH, KRAKEN_HEIGHT).expect("decode");
        assert_eq!(hdr.width, 320);
        assert_eq!(hdr.height, 320);
        assert_eq!(hdr.seq, 7);
        assert_eq!(hdr.unix_ms, 1234);
        assert_eq!(pixels.len(), KRAKEN_PAYLOAD_BYTES);
        assert_eq!(pixels[pixels.len() - 1], 0x5A);
    }

    #[test]
    fn decode_dims_rejects_wrong_dimensions_and_length() {
        let hd = encode_frame(FRAME_WIDTH, FRAME_HEIGHT, 1, 1);
        assert_eq!(
            decode_dims(&hd, KRAKEN_WIDTH, KRAKEN_HEIGHT),
            Err(FrameError::Dimensions)
        );
        let mut wrong_len = hd.clone();
        wrong_len.truncate(wrong_len.len() - 1);
        assert_eq!(
            decode_dims(&wrong_len, FRAME_WIDTH, FRAME_HEIGHT),
            Err(FrameError::Length)
        );
        let mut extra = hd;
        extra.push(0);
        assert_eq!(
            decode_dims(&extra, FRAME_WIDTH, FRAME_HEIGHT),
            Err(FrameError::Length)
        );
    }

    #[test]
    fn rejects_non_zero_reserved_bytes() {
        let mut buf = encode_frame(FRAME_WIDTH, FRAME_HEIGHT, 1, 1);
        buf[20] = 1;
        assert_eq!(decode(&buf), Err(FrameError::Flags));
        let mut kraken = encode_frame(KRAKEN_WIDTH, KRAKEN_HEIGHT, 1, 1);
        kraken[22] = 0x80;
        assert_eq!(
            decode_dims(&kraken, KRAKEN_WIDTH, KRAKEN_HEIGHT),
            Err(FrameError::Flags)
        );
    }

    #[test]
    fn freshness_boundaries_and_rejections() {
        // A zero timestamp is never fresh.
        assert!(!is_fresh(0, 1_000, 5_000, 5_000));
        // Exact now and exact stale boundary are fresh.
        assert!(is_fresh(1_000, 1_000, 0, 0));
        assert!(is_fresh(1_000, 6_000, 5_000, 5_000));
        assert!(is_fresh(1_000, 1_001, 500, 5_000));
        // One millisecond past stale is rejected.
        assert!(!is_fresh(1_000, 6_001, 5_000, 5_000));
        // Future skew up to the allowance is fresh; one millisecond past is not.
        assert!(is_fresh(11_000, 6_000, 5_000, 5_000));
        assert!(!is_fresh(11_001, 6_000, 5_000, 5_000));
        // Saturation near the ends of the range must not accept bad values.
        assert!(is_fresh(u64::MAX, 0, 5_000, u64::MAX));
        assert!(!is_fresh(1, 0, 5_000, 0));
    }
}
