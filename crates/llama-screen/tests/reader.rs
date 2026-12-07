//! The bounded readers must accept real snapshots and refuse symlinks and
//! oversized files before any parse.

use std::path::{Path, PathBuf};

use llama_core::{dash, wire};
use llama_screen::demo::demo_scene;
use llama_screen::reader::{read_dash, read_snapshot};

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("screen-reader-{label}-{}-{n}", std::process::id()));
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

fn valid_snapshot_bytes() -> Vec<u8> {
    let (snap, _) = demo_scene();
    wire::to_json(&snap).expect("encode snapshot")
}

fn valid_dash_bytes() -> Vec<u8> {
    let (_, dash_state) = demo_scene();
    dash::to_json(&dash_state).expect("encode dash")
}

#[test]
fn reads_a_valid_snapshot_and_dash() {
    let scratch = Scratch::new("ok");
    let snap = scratch.path().join("snapshot.json");
    let dash_path = scratch.path().join("dash.json");
    std::fs::write(&snap, valid_snapshot_bytes()).expect("snapshot");
    std::fs::write(&dash_path, valid_dash_bytes()).expect("dash");

    assert!(read_snapshot(&snap).is_ok());
    assert!(read_dash(&dash_path).is_ok());
}

#[test]
fn rejects_a_symlinked_snapshot() {
    let scratch = Scratch::new("symlink");
    let real = scratch.path().join("real.json");
    let link = scratch.path().join("snapshot.json");
    std::fs::write(&real, valid_snapshot_bytes()).expect("real");
    std::os::unix::fs::symlink(&real, &link).expect("symlink");
    assert!(
        read_snapshot(&link).is_err(),
        "O_NOFOLLOW must refuse a symlinked snapshot"
    );
}

#[test]
fn rejects_a_symlinked_dash() {
    let scratch = Scratch::new("symlink-dash");
    let real = scratch.path().join("real.json");
    let link = scratch.path().join("dash.json");
    std::fs::write(&real, valid_dash_bytes()).expect("real");
    std::os::unix::fs::symlink(&real, &link).expect("symlink");
    assert!(
        read_dash(&link).is_err(),
        "O_NOFOLLOW must refuse a symlink"
    );
}

#[test]
fn rejects_an_oversized_snapshot() {
    let scratch = Scratch::new("big");
    let snap = scratch.path().join("snapshot.json");
    std::fs::write(&snap, vec![b' '; wire::MAX_BYTES + 1]).expect("big");
    let err = read_snapshot(&snap).expect_err("oversized snapshot");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn rejects_an_oversized_dash() {
    let scratch = Scratch::new("big-dash");
    let dash_path = scratch.path().join("dash.json");
    std::fs::write(&dash_path, vec![b' '; dash::DASH_MAX_BYTES + 1]).expect("big");
    assert!(read_dash(&dash_path).is_err());
}

#[test]
fn rejects_a_directory_named_like_a_snapshot() {
    let scratch = Scratch::new("dir");
    let snap = scratch.path().join("snapshot.json");
    std::fs::create_dir(&snap).expect("dir");
    assert!(
        read_snapshot(&snap).is_err(),
        "a directory is not a regular file"
    );
}
