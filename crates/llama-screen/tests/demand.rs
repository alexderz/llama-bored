//! On-demand `frame.rgb` viewer tracking (`FrameDemand`) via Linux `inotify`:
//! viewer `open()` activates demand and wakes `wait_or_sleep` immediately,
//! atomic `FramePublisher::publish()` cycles never self-trigger or break the
//! parent-directory watch, and demand leases expire cleanly after their TTL.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use llama_screen::frame_out::{FrameDemand, FramePublisher};
use llama_screen::render::{HEIGHT, WIDTH};
use tiny_skia::{Color, Pixmap};

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("screen-demand-{label}-{}-{n}", std::process::id()));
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

fn painted(r: u8, g: u8, b: u8) -> Pixmap {
    let mut pixmap = Pixmap::new(WIDTH, HEIGHT).expect("pixmap");
    pixmap.fill(Color::from_rgba8(r, g, b, 255));
    pixmap
}

#[test]
fn publish_does_not_self_trigger_and_open_activates_demand() {
    let scratch = Scratch::new("open-and-publish");
    let target = scratch.path().join("frame.rgb");

    let mut publisher = FramePublisher::open(&target).expect("open publisher");
    let mut demand = FrameDemand::new(&target, Duration::from_secs(5)).expect("open demand");

    let t0 = Instant::now();
    assert!(!demand.is_active(t0), "starts inactive before any viewer");

    // Atomic publish (.tmp + renameat) must not self-trigger demand.
    publisher.publish(&painted(10, 20, 30)).expect("publish 1");
    assert!(
        !demand.poll_events(t0),
        "publish must not trigger IN_OPEN on frame.rgb"
    );
    assert!(!demand.is_active(t0));

    // Unrelated sibling files in the same directory must not trigger demand.
    let other = scratch.path().join("other.rgb");
    std::fs::write(&other, b"noop").expect("write sibling");
    let _other_fd = File::open(&other).expect("open sibling");
    assert!(!demand.poll_events(t0));
    assert!(!demand.is_active(t0));

    // Opening frame.rgb triggers IN_OPEN and activates demand for the TTL.
    let _viewer = File::open(&target).expect("viewer open");
    assert!(
        demand.poll_events(t0),
        "opening frame.rgb must trigger demand"
    );
    assert!(demand.is_active(t0));
    assert!(demand.is_active(t0 + Duration::from_secs(4)));
}

#[test]
fn multiple_atomic_publishes_preserve_watch_and_detect_later_opens() {
    let scratch = Scratch::new("multi-publish");
    let target = scratch.path().join("frame.rgb");

    let mut publisher = FramePublisher::open(&target).expect("open publisher");
    let mut demand = FrameDemand::new(&target, Duration::from_secs(2)).expect("open demand");

    for i in 0..5_u8 {
        publisher
            .publish(&painted(i, i.wrapping_add(1), i.wrapping_add(2)))
            .expect("publish cycle");
    }

    let t0 = Instant::now();
    assert!(
        !demand.poll_events(t0),
        "repeated atomic publishes must never self-trigger"
    );
    assert!(!demand.is_active(t0));

    // Parent-directory watch must still see opens after inode replacements.
    let _viewer = File::open(&target).expect("open after publishes");
    assert!(demand.poll_events(t0));
    assert!(demand.is_active(t0));

    // Demand expires cleanly at TTL and re-activates on a later open after more publishes.
    let after_ttl = t0 + Duration::from_secs(2);
    assert!(
        !demand.is_active(after_ttl),
        "demand must expire once TTL elapses"
    );

    publisher.publish(&painted(99, 88, 77)).expect("publish 6");
    assert!(!demand.poll_events(after_ttl));
    assert!(!demand.is_active(after_ttl));

    let _viewer2 = File::open(&target).expect("second viewer open");
    let t2 = after_ttl + Duration::from_millis(10);
    assert!(demand.poll_events(t2));
    assert!(demand.is_active(t2));
}

#[test]
fn wait_or_sleep_wakes_immediately_on_viewer_open_and_ignores_siblings() {
    let scratch = Scratch::new("wakeup");
    let target = scratch.path().join("frame.rgb");

    let mut publisher = FramePublisher::open(&target).expect("open publisher");
    publisher.publish(&painted(1, 2, 3)).expect("initial frame");
    let mut demand = FrameDemand::new(&target, Duration::from_secs(5)).expect("open demand");

    let sibling = scratch.path().join("sibling.tmp");
    std::fs::write(&sibling, b"x").expect("sibling");

    let target_bg = target.clone();
    let sibling_bg = sibling.clone();
    let opener = thread::spawn(move || {
        thread::sleep(Duration::from_millis(30));
        let _s = File::open(&sibling_bg).expect("open sibling");
        thread::sleep(Duration::from_millis(30));
        let _v = File::open(&target_bg).expect("open target");
    });

    let start = Instant::now();
    let woke = demand.wait_or_sleep(Duration::from_secs(2), start);
    let elapsed = start.elapsed();
    opener.join().expect("opener thread");

    assert!(woke, "wait_or_sleep must return true on frame.rgb IN_OPEN");
    assert!(
        elapsed >= Duration::from_millis(50),
        "sibling open must not wake wait_or_sleep early (elapsed {elapsed:?})"
    );
    assert!(
        elapsed < Duration::from_millis(500),
        "viewer open must wake wait_or_sleep promptly (elapsed {elapsed:?})"
    );
    assert!(demand.is_active(Instant::now()));
}

#[test]
fn always_active_fallback_never_expires() {
    let mut demand = FrameDemand::always_active();
    let now = Instant::now();
    assert!(demand.is_active(now));
    assert!(demand.is_active(now + Duration::from_secs(3600)));
    assert!(!demand.poll_events(now));
}
