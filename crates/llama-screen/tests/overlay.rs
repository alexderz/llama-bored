//! Optional external overlay frame reader: fresh frames load into a pixmap,
//! stale, future, symlinked, world-writable, wrong-sized and missing frames
//! are refused for built-in fallback.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use llama_core::framefile::{
    FRAME_FILE_BYTES, FRAME_HEIGHT, FRAME_PAYLOAD_BYTES, FRAME_WIDTH, FrameHeader, HEADER_BYTES,
    encode_header,
};
use llama_screen::overlay::{OverlayReader, OverlayStatus};

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("screen-overlay-{label}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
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

fn assert_normalised_frame(width: u32, height: u32) -> Vec<u8> {
    assert_eq!(width, FRAME_WIDTH);
    assert_eq!(height, FRAME_HEIGHT);
    let mut rgb = vec![0_u8; FRAME_PAYLOAD_BYTES];
    rgb[0] = 11;
    rgb[1] = 22;
    rgb[2] = 33;
    rgb
}

fn write_frame(path: &Path, seq: u32, unix_ms: u64) -> Vec<u8> {
    let rgb = assert_normalised_frame(FRAME_WIDTH, FRAME_HEIGHT);
    let mut bytes = vec![0_u8; FRAME_FILE_BYTES];
    bytes[..HEADER_BYTES].copy_from_slice(&encode_header(FrameHeader {
        width: FRAME_WIDTH,
        height: FRAME_HEIGHT,
        seq,
        unix_ms,
    }));
    bytes[HEADER_BYTES..].copy_from_slice(&rgb);
    std::fs::write(path, &bytes).expect("write frame");
    bytes
}

#[test]
fn reads_a_fresh_1920x1080_overlay_into_a_pixmap() {
    let scratch = Scratch::new("fresh");
    let path = scratch.path().join("screen.rgb");
    write_frame(&path, 5, 1_000_000);
    let mut reader = OverlayReader::new(&path, Duration::from_secs(5));
    let pixmap = reader.read(1_000_000).expect("fresh overlay");
    assert_eq!(pixmap.width(), FRAME_WIDTH);
    assert_eq!(pixmap.height(), FRAME_HEIGHT);
    let pixel = pixmap.pixel(0, 0).expect("pixel");
    assert_eq!((pixel.red(), pixel.green(), pixel.blue()), (11, 22, 33));
    assert_eq!(pixel.alpha(), 255);
    // Exact stale boundary is still fresh.
    assert!(reader.read(1_005_000).is_some());
}

#[test]
fn stale_future_skew_missing_and_wrong_size_fall_back() {
    let scratch = Scratch::new("refusals");
    let path = scratch.path().join("screen.rgb");
    let mut reader = OverlayReader::new(&path, Duration::from_secs(5));
    assert!(reader.read(1_000_000).is_none(), "missing file");

    write_frame(&path, 1, 1_000_000);
    assert!(reader.read(1_005_001).is_none(), "one ms stale");
    write_frame(&path, 2, 1_006_000);
    assert!(reader.read(1_000_000).is_none(), "more than 5 s future");
    assert!(
        reader.read(1_001_000).is_some(),
        "exact future skew allowed"
    );

    write_frame(&path, 3, 1_000_000);
    let mut bytes = std::fs::read(&path).expect("read");
    bytes.truncate(bytes.len() - 1);
    std::fs::write(&path, &bytes).expect("short frame");
    assert!(reader.read(1_000_000).is_none(), "wrong size");
    let extra = vec![0_u8; FRAME_FILE_BYTES + 1];
    std::fs::write(&path, extra).expect("long frame");
    assert!(reader.read(1_000_000).is_none(), "oversized");
}

#[test]
fn refuses_symlink_and_world_writable_files() {
    let scratch = Scratch::new("security");
    let real = scratch.path().join("real.rgb");
    write_frame(&real, 1, 1_000_000);
    let link = scratch.path().join("screen.rgb");
    std::os::unix::fs::symlink(&real, &link).expect("symlink");
    let mut reader = OverlayReader::new(&link, Duration::from_secs(5));
    assert!(reader.read(1_000_000).is_none(), "symlink refused");

    let world = scratch.path().join("world.rgb");
    write_frame(&world, 1, 1_000_000);
    std::fs::set_permissions(&world, std::fs::Permissions::from_mode(0o666))
        .expect("world writable");
    let mut reader = OverlayReader::new(&world, Duration::from_secs(5));
    assert!(reader.read(1_000_000).is_none(), "world-writable refused");

    std::fs::set_permissions(&world, std::fs::Permissions::from_mode(0o640))
        .expect("group readable");
    let mut reader = OverlayReader::new(&world, Duration::from_secs(5));
    assert!(reader.read(1_000_000).is_some(), "0640 accepted");
}

#[test]
fn refuses_bad_header_reserved_bytes_and_wrong_dimensions() {
    let scratch = Scratch::new("header");
    let path = scratch.path().join("screen.rgb");
    write_frame(&path, 1, 1_000_000);
    let mut bytes = std::fs::read(&path).expect("read");
    bytes[20] = 1;
    std::fs::write(&path, bytes).expect("flags");
    let mut reader = OverlayReader::new(&path, Duration::from_secs(5));
    assert!(reader.read(1_000_000).is_none(), "reserved flags refused");

    let mut wrong = vec![0_u8; FRAME_FILE_BYTES];
    wrong[..HEADER_BYTES].copy_from_slice(&encode_header(FrameHeader {
        width: 320,
        height: 320,
        seq: 1,
        unix_ms: 1_000_000,
    }));
    std::fs::write(&path, &wrong).expect("wrong dims");
    assert!(reader.read(1_000_000).is_none(), "wrong dims refused");
}

#[test]
fn read_into_reuses_preallocated_pixmap_and_leaves_it_untouched_on_refusal() {
    let scratch = Scratch::new("read-into");
    let path = scratch.path().join("screen.rgb");
    let mut pixmap = tiny_skia::Pixmap::new(FRAME_WIDTH, FRAME_HEIGHT).expect("pixmap");
    pixmap.fill(tiny_skia::Color::from_rgba8(99, 88, 77, 255));
    let mut reader = OverlayReader::new(&path, Duration::from_secs(5));

    // Missing file returns false and preserves existing pixels.
    assert!(!reader.read_into(&mut pixmap, 1_000_000));
    let untouched = pixmap.pixel(0, 0).expect("pixel");
    assert_eq!(
        (untouched.red(), untouched.green(), untouched.blue()),
        (99, 88, 77)
    );

    // Fresh frame overwrites pixels in place and returns true.
    write_frame(&path, 9, 1_000_000);
    assert!(reader.read_into(&mut pixmap, 1_000_000));
    let updated = pixmap.pixel(0, 0).expect("pixel");
    assert_eq!(
        (updated.red(), updated.green(), updated.blue()),
        (11, 22, 33)
    );

    // Wrong-sized target pixmap is rejected without panic.
    let mut small = tiny_skia::Pixmap::new(64, 64).expect("small");
    assert!(!reader.read_into(&mut small, 1_000_000));
}

fn write_frame_color(path: &Path, seq: u32, unix_ms: u64, rgb0: (u8, u8, u8)) {
    let mut bytes = vec![0_u8; FRAME_FILE_BYTES];
    bytes[..HEADER_BYTES].copy_from_slice(&encode_header(FrameHeader {
        width: FRAME_WIDTH,
        height: FRAME_HEIGHT,
        seq,
        unix_ms,
    }));
    bytes[HEADER_BYTES] = rgb0.0;
    bytes[HEADER_BYTES + 1] = rgb0.1;
    bytes[HEADER_BYTES + 2] = rgb0.2;
    std::fs::write(path, &bytes).expect("write frame");
}

#[test]
fn read_into_if_changed_skips_unchanged_and_tracks_staleness_and_replacement() {
    let scratch = Scratch::new("if-changed");
    let path = scratch.path().join("screen.rgb");
    let mut pixmap = tiny_skia::Pixmap::new(FRAME_WIDTH, FRAME_HEIGHT).expect("pixmap");
    pixmap.fill(tiny_skia::Color::from_rgba8(5, 6, 7, 255));
    let mut reader = OverlayReader::new(&path, Duration::from_secs(5));

    // Missing file -> Inactive.
    assert_eq!(
        reader.read_into_if_changed(&mut pixmap, 1_000_000),
        OverlayStatus::Inactive
    );

    // First read of a fresh frame -> Updated.
    write_frame_color(&path, 1, 1_000_000, (11, 22, 33));
    assert_eq!(
        reader.read_into_if_changed(&mut pixmap, 1_000_000),
        OverlayStatus::Updated
    );
    let p = pixmap.pixel(0, 0).expect("pixel");
    assert_eq!((p.red(), p.green(), p.blue()), (11, 22, 33));

    // Subsequent read while unchanged and fresh -> Unchanged (does not re-decode into pixmap).
    pixmap.fill(tiny_skia::Color::from_rgba8(77, 88, 99, 255));
    assert_eq!(
        reader.read_into_if_changed(&mut pixmap, 1_004_999),
        OverlayStatus::Unchanged
    );
    let sentinel = pixmap.pixel(0, 0).expect("pixel");
    assert_eq!(
        (sentinel.red(), sentinel.green(), sentinel.blue()),
        (77, 88, 99),
        "Unchanged must skip copying the 6.2 MB pixel payload"
    );

    // Same unchanged file aging past stale_after_s -> Inactive and clears cache.
    assert_eq!(
        reader.read_into_if_changed(&mut pixmap, 1_005_001),
        OverlayStatus::Inactive
    );

    // Atomic replacement (tmp + rename) with a fresh frame -> Updated.
    let tmp = scratch.path().join("screen.rgb.tmp");
    write_frame_color(&tmp, 2, 1_006_000, (44, 55, 66));
    std::fs::rename(&tmp, &path).expect("atomic rename");
    assert_eq!(
        reader.read_into_if_changed(&mut pixmap, 1_006_000),
        OverlayStatus::Updated
    );
    let p2 = pixmap.pixel(0, 0).expect("pixel");
    assert_eq!((p2.red(), p2.green(), p2.blue()), (44, 55, 66));

    // Another unchanged read -> Unchanged.
    assert_eq!(
        reader.read_into_if_changed(&mut pixmap, 1_006_500),
        OverlayStatus::Unchanged
    );

    // In-place overwrite with a new seq (even within the same mtime tick) -> Updated.
    write_frame_color(&path, 3, 1_006_500, (90, 91, 92));
    assert_eq!(
        reader.read_into_if_changed(&mut pixmap, 1_006_500),
        OverlayStatus::Updated
    );
    let p3 = pixmap.pixel(0, 0).expect("pixel");
    assert_eq!((p3.red(), p3.green(), p3.blue()), (90, 91, 92));
}
