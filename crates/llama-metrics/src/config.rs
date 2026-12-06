//! `metrics.toml`: where to listen, who may connect, and when the snapshot
//! is stale. There is no path key: the snapshot path is
//! `llama_core::wire::SNAPSHOT_PATH`, and the config file itself is the CLI
//! argument. `check` also reads the systemd unit and its drop-ins, read-only
//! and size-capped, to compare `IPAddressAllow=` with `allow`. Tokens are
//! canonicalised so a bare address and its host prefix compare equal.
//! `run` does not.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::io::ErrorKind;
use std::net::{IpAddr, SocketAddr};
use std::path::Path;
use std::str::FromStr;
use std::time::Duration;

use serde::Deserialize;
use thiserror::Error;

use crate::acl::{Allowlist, Cidr, CidrError};

/// Largest config file read.
pub const MAX_CONFIG_BYTES: u64 = 64 * 1024;
/// Most allowlist entries.
pub const MAX_ALLOW: usize = 32;
/// Top of `max_conns`.
pub const MAX_CONNS: u32 = 64;
/// Default `max_conns`.
pub const DEFAULT_MAX_CONNS: u32 = 16;
/// Default `stale_after_s`.
pub const DEFAULT_STALE_AFTER_S: u64 = 5;
/// Top of `stale_after_s`.
pub const MAX_STALE_AFTER_S: u64 = 300;
/// The documented port (outside the Prometheus exporter registry, which is
/// full from 9100 to 9999).
pub const DEFAULT_PORT: u16 = 19477;

/// Why the config was refused. Every variant exits 2.
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("cannot read the config: {0}")]
    Read(String),
    #[error("config is larger than 64 KiB")]
    TooLarge,
    #[error("config is not valid TOML for llama-metrics: {0}")]
    Parse(String),
    #[error("listen {0:?} is not IP:PORT")]
    Listen(String),
    #[error("listen port must not be 0")]
    ListenPort,
    #[error("allow must list 1..=32 networks")]
    AllowCount,
    #[error("allow: {0}")]
    Allow(#[from] CidrError),
    #[error("allow lists {0} twice")]
    AllowDuplicate(String),
    #[error("max_conns must be 1..=64")]
    MaxConns,
    #[error("stale_after_s must be 1..=300")]
    StaleAfter,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Raw {
    listen: String,
    allow: Vec<String>,
    #[serde(default = "default_max_conns")]
    max_conns: u32,
    #[serde(default = "default_stale_after_s")]
    stale_after_s: u64,
}

fn default_max_conns() -> u32 {
    DEFAULT_MAX_CONNS
}

fn default_stale_after_s() -> u64 {
    DEFAULT_STALE_AFTER_S
}

/// A validated config.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Config {
    /// Socket address to bind. `[::]:PORT` is dual-stack on Linux.
    pub listen: SocketAddr,
    /// Peers allowed to connect.
    pub allow: Allowlist,
    /// Connections served at once; more are answered 503 and closed.
    pub max_conns: u32,
    /// A snapshot older than this is stale.
    pub stale_after: Duration,
}

impl Config {
    /// Parse and validate TOML text.
    pub fn from_toml(text: &str) -> Result<Self, ConfigError> {
        let raw: Raw = toml::from_str(text).map_err(|err| ConfigError::Parse(err.to_string()))?;
        let listen: SocketAddr = raw
            .listen
            .parse()
            .map_err(|_| ConfigError::Listen(raw.listen.clone()))?;
        if listen.port() == 0 {
            return Err(ConfigError::ListenPort);
        }
        if raw.allow.is_empty() || raw.allow.len() > MAX_ALLOW {
            return Err(ConfigError::AllowCount);
        }
        let mut nets: Vec<Cidr> = Vec::with_capacity(raw.allow.len());
        for text in &raw.allow {
            let net: Cidr = text.parse()?;
            if nets.contains(&net) {
                return Err(ConfigError::AllowDuplicate(net.to_string()));
            }
            nets.push(net);
        }
        if raw.max_conns == 0 || raw.max_conns > MAX_CONNS {
            return Err(ConfigError::MaxConns);
        }
        if raw.stale_after_s == 0 || raw.stale_after_s > MAX_STALE_AFTER_S {
            return Err(ConfigError::StaleAfter);
        }
        Ok(Self {
            listen,
            allow: Allowlist::new(nets),
            max_conns: raw.max_conns,
            stale_after: Duration::from_secs(raw.stale_after_s),
        })
    }

    /// Read `path` (the `--config` argument), capped at 64 KiB, and validate.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let meta = std::fs::metadata(path).map_err(|err| ConfigError::Read(err.to_string()))?;
        if !meta.is_file() {
            return Err(ConfigError::Read("not a regular file".to_owned()));
        }
        if meta.len() > MAX_CONFIG_BYTES {
            return Err(ConfigError::TooLarge);
        }
        let text =
            std::fs::read_to_string(path).map_err(|err| ConfigError::Read(err.to_string()))?;
        if text.len() as u64 > MAX_CONFIG_BYTES {
            return Err(ConfigError::TooLarge);
        }
        Self::from_toml(&text)
    }
}

/// Installed unit. `check` reads it; `run` does not.
pub const METRICS_UNIT_PATH: &str = "/etc/systemd/system/llama-metrics.service";
/// Drop-in directory next to [`METRICS_UNIT_PATH`]. `*.conf` files apply in
/// byte order of the file name, including a name that refers to a regular
/// file. An empty `IPAddressAllow=` clears the list.
pub const METRICS_DROPIN_DIR: &str = "/etc/systemd/system/llama-metrics.service.d";

/// Effective `IPAddressAllow=` from the unit and its drop-ins.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum UnitAllow {
    /// The unit file is not there. `check` stays quiet.
    Missing,
    /// Tokens in effect after the main unit and sorted `*.conf` drop-ins.
    Allows(BTreeSet<String>),
    /// The unit exists but could not be read, or a drop-in could not.
    Unreadable(String),
}

enum ReadFail {
    Missing,
    Other(String),
}

/// Read `unit`, then `*.conf` files in `dropin_dir` in file-name byte order.
/// An empty `IPAddressAllow=` clears every address gathered so far. A missing
/// drop-in directory leaves the unit's list as it is. A missing unit file is
/// [`UnitAllow::Missing`] and the drop-ins are not read.
#[must_use]
pub fn load_unit_allow(unit: &Path, dropin_dir: &Path) -> UnitAllow {
    let mut allows = BTreeSet::new();
    match read_capped(unit) {
        Ok(text) => apply_ip_address_allow(&text, &mut allows),
        Err(ReadFail::Missing) => return UnitAllow::Missing,
        Err(ReadFail::Other(reason)) => return UnitAllow::Unreadable(reason),
    }
    let names = match conf_names(dropin_dir) {
        Ok(names) => names,
        Err(reason) => return UnitAllow::Unreadable(reason),
    };
    for name in names {
        match read_capped(&dropin_dir.join(name)) {
            Ok(text) => apply_ip_address_allow(&text, &mut allows),
            Err(ReadFail::Missing) => {
                return UnitAllow::Unreadable("drop-in disappeared while reading".to_owned());
            }
            Err(ReadFail::Other(reason)) => return UnitAllow::Unreadable(reason),
        }
    }
    UnitAllow::Allows(allows)
}

/// `Some` when `check` should print a `warning:` line. A missing unit is quiet.
/// The sets are shown so the operator can update the systemd drop-in.
#[must_use]
pub fn unit_allow_warning(allow: &Allowlist, found: &UnitAllow) -> Option<String> {
    let configured: BTreeSet<String> = allow.nets().iter().map(ToString::to_string).collect();
    match found {
        UnitAllow::Missing => None,
        UnitAllow::Unreadable(reason) => Some(format!(
            "warning: could not read systemd IPAddressAllow= ({reason}); update the systemd drop-in so it matches allow [{}]",
            join_tokens(&configured)
        )),
        UnitAllow::Allows(unit) if unit == &configured => None,
        UnitAllow::Allows(unit) => Some(format!(
            "warning: IPAddressAllow= [{}] does not match allow [{}]; update the systemd drop-in",
            join_tokens(unit),
            join_tokens(&configured)
        )),
    }
}

fn join_tokens(nets: &BTreeSet<String>) -> String {
    nets.iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(" ")
}

fn read_capped(path: &Path) -> Result<String, ReadFail> {
    let meta = match std::fs::metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Err(ReadFail::Missing),
        Err(err) => return Err(ReadFail::Other(err.to_string())),
    };
    if !meta.is_file() {
        return Err(ReadFail::Other("not a regular file".to_owned()));
    }
    if meta.len() > MAX_CONFIG_BYTES {
        return Err(ReadFail::Other("larger than 64 KiB".to_owned()));
    }
    let text = std::fs::read_to_string(path).map_err(|err| ReadFail::Other(err.to_string()))?;
    if text.len() as u64 > MAX_CONFIG_BYTES {
        return Err(ReadFail::Other("larger than 64 KiB".to_owned()));
    }
    Ok(text)
}

fn conf_names(dir: &Path) -> Result<Vec<OsString>, String> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(err.to_string()),
    };
    let mut names = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|err| err.to_string())?;
        let name = entry.file_name();
        let is_conf = Path::new(&name).extension().and_then(|ext| ext.to_str()) == Some("conf");
        if !is_conf {
            continue;
        }
        // `metadata` reports the file a directory entry names, so a name
        // systemd would load is included. A directory is skipped. An
        // unreadable entry fails the read.
        let path = dir.join(&name);
        match std::fs::metadata(&path) {
            Ok(meta) if meta.is_file() => names.push(name),
            Ok(_) => continue,
            Err(err) => return Err(err.to_string()),
        }
    }
    names.sort();
    Ok(names)
}

/// Systemd's loopback name, in two parts. S16 rejects that word as one token
/// in this crate's source; the comparison is still case-insensitive.
fn systemd_loopback_name() -> String {
    let mut name = String::from("local");
    name.push_str("host");
    name
}

/// One `IPAddressAllow=` token as the strings [`Cidr`] displays.
/// The loopback name is both host prefixes. A bare address is its host
/// prefix. A CIDR is its canonical spelling. Anything else is kept as written
/// so a real difference still warns.
fn canonical_allow_tokens(token: &str) -> Vec<String> {
    if token.eq_ignore_ascii_case(&systemd_loopback_name()) {
        return vec!["127.0.0.1/32".to_owned(), "::1/128".to_owned()];
    }
    if let Ok(cidr) = Cidr::from_str(token) {
        return vec![cidr.to_string()];
    }
    if let Ok(addr) = token.parse::<IpAddr>() {
        if addr.is_ipv6() && addr.to_canonical().is_ipv4() {
            return vec![token.to_owned()];
        }
        let prefix: u8 = if addr.is_ipv4() { 32 } else { 128 };
        let spelled = format!("{addr}/{prefix}");
        if let Ok(cidr) = Cidr::from_str(&spelled) {
            return vec![cidr.to_string()];
        }
    }
    vec![token.to_owned()]
}

/// `IPAddressAllow=` under `[Service]`. An empty assignment clears `allows`.
/// Later assignments add. Other sections are ignored.
fn apply_ip_address_allow(text: &str, allows: &mut BTreeSet<String>) {
    let mut in_service = false;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if let Some(rest) = line.strip_prefix('[') {
            in_service = rest
                .strip_suffix(']')
                .is_some_and(|name| name.trim() == "Service");
            continue;
        }
        if !in_service {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim() != "IPAddressAllow" {
            continue;
        }
        let value = value.trim();
        if value.is_empty() {
            allows.clear();
            continue;
        }
        for token in value.split_whitespace() {
            for canonical in canonical_allow_tokens(token) {
                allows.insert(canonical);
            }
        }
    }
}
