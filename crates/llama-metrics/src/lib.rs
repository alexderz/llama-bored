//! llama-metrics: a Prometheus exporter for the llama-watch snapshot.
//!
//! It is one of two processes in this workspace with a listening socket
//! (llama-cast, the DLNA streamer, is the other), and it can reach nothing
//! sensitive: `run` reads one file, the snapshot, through llama-core's
//! validated parser, and serves `GET /metrics` to an in-process CIDR
//! allowlist. `check` also reads the systemd unit and its drop-ins,
//! read-only and size-capped, and warns when `IPAddressAllow=` disagrees
//! with `allow`. It opens no device, reads no `/proc` or `/sys`, and dials
//! nothing. S16 (`tests/s16_metrics_scan.rs`) fences the source.

#![forbid(unsafe_code)]

pub mod acl;
pub mod config;
pub mod expo;
pub mod http;
pub mod service;
pub mod snapshot;
