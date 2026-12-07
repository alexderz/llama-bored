//! `render_frame` smoke tests: the demo scene, a snapshot-only fallback with
//! no `dash.json`, and a completely empty tick all paint a full 1920x1080 RGBA
//! pixmap without panicking.

use llama_screen::canvas::FontBank;
use llama_screen::demo::demo_scene;
use llama_screen::render::{HEIGHT, WIDTH, render_frame};
use tiny_skia::Pixmap;

fn new_pixmap() -> Pixmap {
    Pixmap::new(WIDTH, HEIGHT).expect("1920x1080 pixmap")
}

#[test]
fn demo_scene_renders_a_full_frame() {
    let (snap, dash) = demo_scene();
    let mut pixmap = new_pixmap();
    let mut fonts = FontBank::load();
    render_frame(&mut pixmap, &mut fonts, Some(&snap), Some(&dash), "THERMAL");

    assert_eq!(pixmap.width(), WIDTH);
    assert_eq!(pixmap.height(), HEIGHT);
    assert_eq!(
        pixmap.data().len(),
        (WIDTH as usize) * (HEIGHT as usize) * 4,
        "RGBA8888 buffer"
    );
    // The demo scene paints beyond the flat page background, so at least one
    // pixel differs from the top-left background pixel.
    let bg = [
        pixmap.data()[0],
        pixmap.data()[1],
        pixmap.data()[2],
        pixmap.data()[3],
    ];
    assert!(
        pixmap.data().as_chunks::<4>().0.iter().any(|px| px != &bg),
        "the frame must contain rendered content"
    );
}

#[test]
fn snapshot_only_falls_back_without_dash() {
    let (snap, _) = demo_scene();
    let mut pixmap = new_pixmap();
    let mut fonts = FontBank::load();
    render_frame(&mut pixmap, &mut fonts, Some(&snap), None, "POWER");
    assert_eq!(
        pixmap.data().len(),
        (WIDTH as usize) * (HEIGHT as usize) * 4
    );
}

#[test]
fn no_data_still_paints_a_full_background() {
    let mut pixmap = new_pixmap();
    let mut fonts = FontBank::load();
    render_frame(&mut pixmap, &mut fonts, None, None, "THERMAL");
    assert_eq!(pixmap.width(), WIDTH);
    assert_eq!(pixmap.height(), HEIGHT);
    assert_eq!(
        pixmap.data().len(),
        (WIDTH as usize) * (HEIGHT as usize) * 4
    );
}
