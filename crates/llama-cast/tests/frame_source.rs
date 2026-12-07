//! `RawFrameSource` (llama-screen -> llama-cast): reads a valid frame, and
//! holds the last good frame when the file disappears or is corrupt so a
//! live stream never blanks mid-publish.

use std::path::{Path, PathBuf};

use llama_cast::render::FRAME_BYTES;
use llama_cast::source::{FrameSource, RawFrameSource};
use llama_core::framefile::{
    self, FRAME_FILE_BYTES, FRAME_HEIGHT, FRAME_WIDTH, FrameHeader, HEADER_BYTES,
};

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("cast-frame-{label}-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&path).expect("scratch");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn frame_file(fill: u8, seq: u32) -> Vec<u8> {
    let header = framefile::encode_header(FrameHeader {
        width: FRAME_WIDTH,
        height: FRAME_HEIGHT,
        seq,
        unix_ms: 1_796_602_261_200,
    });
    let mut buf = vec![fill; FRAME_FILE_BYTES];
    buf[..HEADER_BYTES].copy_from_slice(&header);
    buf
}

#[test]
fn reads_a_valid_frame() {
    let scratch = Scratch::new("ok");
    let path = scratch.path().join("frame.rgb");
    std::fs::write(&path, frame_file(0x5A, 7)).expect("frame");

    let source = RawFrameSource::new(path);
    let mut out = vec![0u8; FRAME_BYTES];
    source.frame(&mut out).expect("valid frame reads");
    assert_eq!(out.len(), FRAME_BYTES);
    assert!(out.iter().all(|&b| b == 0x5A), "payload copied verbatim");
}

#[test]
fn holds_the_last_frame_when_the_file_disappears() {
    let scratch = Scratch::new("missing");
    let path = scratch.path().join("frame.rgb");
    std::fs::write(&path, frame_file(0x11, 1)).expect("frame");

    let source = RawFrameSource::new(path.clone());
    let mut out = vec![0u8; FRAME_BYTES];
    source.frame(&mut out).expect("first read");

    std::fs::remove_file(&path).expect("remove frame");
    let mut next = vec![0u8; FRAME_BYTES];
    source
        .frame(&mut next)
        .expect("missing file holds the last frame");
    assert!(
        next.iter().all(|&b| b == 0x11),
        "the last good frame is replayed"
    );
}

#[test]
fn holds_the_last_frame_when_the_file_is_corrupt() {
    let scratch = Scratch::new("corrupt");
    let path = scratch.path().join("frame.rgb");
    std::fs::write(&path, frame_file(0x22, 1)).expect("frame");

    let source = RawFrameSource::new(path.clone());
    let mut out = vec![0u8; FRAME_BYTES];
    source.frame(&mut out).expect("first read");

    // Same length, wrong magic: decode fails, the last frame is kept.
    let mut bad = frame_file(0x33, 2);
    bad[0..8].copy_from_slice(b"BROKEN!!");
    std::fs::write(&path, &bad).expect("corrupt frame");
    let mut next = vec![0u8; FRAME_BYTES];
    source
        .frame(&mut next)
        .expect("corrupt file holds the last frame");
    assert!(
        next.iter().all(|&b| b == 0x22),
        "corruption does not blank the stream"
    );
}

#[test]
fn a_missing_file_before_any_valid_frame_is_an_error() {
    let scratch = Scratch::new("cold");
    let path = scratch.path().join("frame.rgb");
    let source = RawFrameSource::new(path);
    let mut out = vec![0u8; FRAME_BYTES];
    assert!(source.frame(&mut out).is_err(), "no last frame to hold");
}

#[test]
fn a_wrong_sized_buffer_is_refused() {
    let scratch = Scratch::new("bufsize");
    let path = scratch.path().join("frame.rgb");
    std::fs::write(&path, frame_file(0x44, 1)).expect("frame");
    let source = RawFrameSource::new(path);
    let mut small = vec![0u8; FRAME_BYTES - 1];
    assert!(source.frame(&mut small).is_err());
}
