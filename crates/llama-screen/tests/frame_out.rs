//! `FramePublisher` writes a `frame.rgb` that `llama_core::framefile::decode`
//! accepts, keeping the 32-byte header and RGB24 payload in sync.

use std::path::{Path, PathBuf};

use llama_core::framefile::{self, FRAME_FILE_BYTES, FRAME_HEIGHT, FRAME_WIDTH};
use llama_screen::frame_out::FramePublisher;
use llama_screen::render::{HEIGHT, WIDTH};
use tiny_skia::{Color, Pixmap};

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("screen-frame-{label}-{}-{n}", std::process::id()));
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

fn painted(r: u8, g: u8, b: u8) -> Pixmap {
    let mut pixmap = Pixmap::new(WIDTH, HEIGHT).expect("pixmap");
    pixmap.fill(Color::from_rgba8(r, g, b, 255));
    pixmap
}

#[test]
fn published_frame_decodes_back_to_the_pixmap() {
    let scratch = Scratch::new("roundtrip");
    let target = scratch.path().join("frame.rgb");
    let mut publisher = FramePublisher::open(&target).expect("open publisher");

    let pixmap = painted(0x12, 0x34, 0x56);
    publisher.publish(&pixmap).expect("publish");

    let bytes = std::fs::read(&target).expect("frame exists");
    assert_eq!(bytes.len(), FRAME_FILE_BYTES);
    let (header, pixels) = framefile::decode(&bytes).expect("decode");
    assert_eq!(header.width, FRAME_WIDTH);
    assert_eq!(header.height, FRAME_HEIGHT);
    assert_eq!(header.seq, 1, "first publish is seq 1");
    assert_eq!(
        pixels.len(),
        (FRAME_WIDTH as usize) * (FRAME_HEIGHT as usize) * 3
    );
    assert_eq!(&pixels[0..3], &[0x12, 0x34, 0x56]);
    assert_eq!(&pixels[pixels.len() - 3..], &[0x12, 0x34, 0x56]);

    // No temp file is left behind by the atomic rename.
    assert!(
        !scratch.path().join("frame.rgb.tmp").exists(),
        "atomic publish removes its temp file"
    );
}

#[test]
fn each_publish_advances_the_sequence() {
    let scratch = Scratch::new("seq");
    let target = scratch.path().join("frame.rgb");
    let mut publisher = FramePublisher::open(&target).expect("open publisher");

    publisher.publish(&painted(1, 2, 3)).expect("first");
    publisher.publish(&painted(4, 5, 6)).expect("second");

    let bytes = std::fs::read(&target).expect("frame exists");
    let (header, pixels) = framefile::decode(&bytes).expect("decode");
    assert_eq!(header.seq, 2);
    assert_eq!(&pixels[0..3], &[4, 5, 6]);
}

#[test]
fn wrong_sized_pixmap_is_refused_without_writing() {
    let scratch = Scratch::new("size");
    let target = scratch.path().join("frame.rgb");
    let mut publisher = FramePublisher::open(&target).expect("open publisher");
    let small = Pixmap::new(WIDTH / 2, HEIGHT / 2).expect("small pixmap");
    assert!(publisher.publish(&small).is_err());
    assert!(!target.exists(), "a rejected frame must not be written");
}
