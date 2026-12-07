//! S20 safety fence for `llama-screen`: no network sockets, no NVML, no `/proc`,
//! no `/sys`, no USB/HID, no `unsafe`, and no prompt/response text paths.

use std::path::{Path, PathBuf};

const FORBIDDEN: [&str; 12] = [
    "std::net",
    "TcpListener",
    "TcpStream",
    "UdpSocket",
    "ureq",
    "nvml",
    "nusb",
    "hidraw",
    "unsafe ",
    "unsafe{",
    "/proc/",
    "/sys/",
];

#[test]
fn screen_source_reaches_nothing_sensitive() {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    walk(&src_dir, &mut files);
    assert!(!files.is_empty(), "no sources found under src/");
    for path in files {
        let name = path
            .strip_prefix(&src_dir)
            .unwrap_or(&path)
            .display()
            .to_string();
        let text = std::fs::read_to_string(&path).expect("read file");
        for needle in FORBIDDEN {
            assert!(
                !text.contains(needle),
                "S20 violation: {name} contains forbidden token {needle:?}"
            );
        }
    }
}

/// Collect every `.rs` file under `dir`, recursing into subdirectories.
fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("read src") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            walk(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}
