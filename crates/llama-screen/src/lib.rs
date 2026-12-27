#![forbid(unsafe_code)]

//! Pure-CPU 1920x1080 telemetry dashboard renderer for `llama-bored`.
//!
//! Reads only the validated, content-free `snapshot.json` and `dash.json`
//! written by `llama-watch`, renders a crisp rounded-corner pixel interface
//! on the CPU with `tiny-skia` and `fontdue` (0% GPU compute, 0 MB extra
//! VRAM), outputs directly to a Linux DRM/KMS dumb buffer, and atomically
//! writes `/run/llama-screen/frame.rgb` so `llama-cast` streams the same
//! HD picture to TVs.

pub mod canvas;
pub mod config;
pub mod demo;
pub mod drm_out;
pub mod frame_out;
pub mod overlay;
pub mod reader;
pub mod render;
