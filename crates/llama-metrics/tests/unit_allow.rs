//! `IPAddressAllow=` from the unit and its drop-ins, and the check warning.

mod common;

use std::fs;
use std::path::PathBuf;

use llama_metrics::config::{Config, UnitAllow, load_unit_allow, unit_allow_warning};

fn allow_of(list: &str) -> llama_metrics::acl::Allowlist {
    Config::from_toml(&format!("listen = \"127.0.0.1:19477\"\nallow = [{list}]\n"))
        .unwrap()
        .allow
}

fn tree(label: &str) -> (PathBuf, PathBuf) {
    let dir = common::scratch(label);
    let unit = dir.join("llama-metrics.service");
    let dropin = dir.join("llama-metrics.service.d");
    fs::create_dir(&dropin).unwrap();
    (unit, dropin)
}

#[test]
fn a_matching_unit_is_quiet() {
    let (unit, dropin) = tree("unit-match");
    fs::write(
        &unit,
        "\
[Unit]
Description=ignored
IPAddressAllow=10.0.0.0/8

[Service]
# kept
IPAddressAllow = 127.0.0.1/32

[Install]
IPAddressAllow=192.168.1.20/32
",
    )
    .unwrap();
    let found = load_unit_allow(&unit, &dropin);
    assert_eq!(found, UnitAllow::Allows(["127.0.0.1/32".to_owned()].into()));
    assert!(unit_allow_warning(&allow_of("\"127.0.0.1/32\""), &found).is_none());
}

#[test]
fn a_mismatching_unit_warns_with_both_sets() {
    let (unit, dropin) = tree("unit-mismatch");
    fs::write(&unit, "[Service]\nIPAddressAllow=192.168.0.0/16\n").unwrap();
    let found = load_unit_allow(&unit, &dropin);
    let warning = unit_allow_warning(&allow_of("\"127.0.0.1/32\""), &found).unwrap();
    assert!(warning.starts_with("warning:"), "{warning}");
    assert!(warning.contains("192.168.0.0/16"), "{warning}");
    assert!(warning.contains("127.0.0.1/32"), "{warning}");
    assert!(warning.contains("systemd drop-in"), "{warning}");
}

#[test]
fn an_empty_assignment_in_a_later_drop_in_resets_the_list() {
    let (unit, dropin) = tree("unit-reset");
    fs::write(
        &unit,
        "[Service]\nIPAddressAllow=192.168.0.0/16 10.1.0.0/16\n",
    )
    .unwrap();
    // Byte order applies a-first before z-last. The later file clears, then
    // sets loopback. The reverse order would leave 10.2.0.0/16 in the set.
    fs::write(
        dropin.join("a-first.conf"),
        "[Service]\nIPAddressAllow=10.2.0.0/16\n",
    )
    .unwrap();
    fs::write(
        dropin.join("z-last.conf"),
        "[Service]\nIPAddressAllow=\nIPAddressAllow=127.0.0.1/32\n",
    )
    .unwrap();
    let found = load_unit_allow(&unit, &dropin);
    assert_eq!(found, UnitAllow::Allows(["127.0.0.1/32".to_owned()].into()));
    assert!(unit_allow_warning(&allow_of("\"127.0.0.1/32\""), &found).is_none());
}

#[test]
fn a_drop_in_that_appends_a_cidr_warns() {
    let (unit, dropin) = tree("unit-append");
    fs::write(&unit, "[Service]\nIPAddressAllow=127.0.0.1/32\n").unwrap();
    fs::write(
        dropin.join("10-extra.conf"),
        "[Service]\nIPAddressAllow=192.168.1.20/32\n",
    )
    .unwrap();
    fs::write(
        dropin.join("notes.txt"),
        "[Service]\nIPAddressAllow=10.9.0.0/8\n",
    )
    .unwrap();
    fs::create_dir(dropin.join("50-skip.conf")).unwrap();
    let found = load_unit_allow(&unit, &dropin);
    match &found {
        UnitAllow::Allows(nets) => {
            assert!(nets.contains("127.0.0.1/32"), "{nets:?}");
            assert!(nets.contains("192.168.1.20/32"), "{nets:?}");
            assert!(!nets.contains("10.9.0.0/8"), "{nets:?}");
        }
        other => panic!("{other:?}"),
    }
    let warning = unit_allow_warning(&allow_of("\"127.0.0.1/32\""), &found).unwrap();
    assert!(warning.starts_with("warning:"), "{warning}");
    assert!(warning.contains("192.168.1.20/32"), "{warning}");
    assert!(!warning.contains("10.9.0.0/8"), "{warning}");
}

#[test]
fn a_missing_unit_file_does_not_warn() {
    let dir = common::scratch("unit-missing");
    let dropin = dir.join("llama-metrics.service.d");
    fs::create_dir(&dropin).unwrap();
    fs::write(
        dropin.join("10-extra.conf"),
        "[Service]\nIPAddressAllow=192.168.1.20/32\n",
    )
    .unwrap();
    let found = load_unit_allow(&dir.join("llama-metrics.service"), &dropin);
    assert_eq!(found, UnitAllow::Missing);
    assert!(unit_allow_warning(&allow_of("\"127.0.0.1/32\""), &found).is_none());
}

#[test]
fn an_unreadable_unit_warns_and_check_is_the_only_caller() {
    let (unit, dropin) = tree("unit-huge");
    fs::write(&unit, "x".repeat(70 * 1024)).unwrap();
    let found = load_unit_allow(&unit, &dropin);
    assert!(matches!(found, UnitAllow::Unreadable(_)));
    let warning = unit_allow_warning(&allow_of("\"127.0.0.1/32\""), &found).unwrap();
    assert!(warning.starts_with("warning:"), "{warning}");
    assert!(warning.contains("127.0.0.1/32"), "{warning}");

    let src = include_str!("../src/service.rs");
    let check = src.split_once("if !run").expect("check branch").1;
    let (check, rest) = check.split_once("return 0;").expect("check returns");
    assert!(check.contains("load_unit_allow"));
    assert!(check.contains("unit_allow_warning"));
    assert!(
        !rest.contains("load_unit_allow"),
        "run must not read the unit"
    );
    assert!(!rest.contains("unit_allow_warning"));
}

#[test]
fn equivalent_cidr_spellings_match() {
    let (unit, dropin) = tree("unit-cidr-spell");
    fs::write(&unit, "[Service]\nIPAddressAllow=127.0.0.1\n").unwrap();
    let found = load_unit_allow(&unit, &dropin);
    assert_eq!(found, UnitAllow::Allows(["127.0.0.1/32".to_owned()].into()));
    assert!(unit_allow_warning(&allow_of("\"127.0.0.1/32\""), &found).is_none());

    fs::write(
        &unit,
        "[Service]\nIPAddressAllow=127.0.0.1 localhost ::1 0:0:0:0:0:0:0:1/128\n",
    )
    .unwrap();
    let found = load_unit_allow(&unit, &dropin);
    assert_eq!(
        found,
        UnitAllow::Allows(["127.0.0.1/32".to_owned(), "::1/128".to_owned()].into())
    );
    assert!(unit_allow_warning(&allow_of("\"127.0.0.1/32\", \"::1/128\""), &found).is_none());

    fs::write(
        &unit,
        "[Service]\nIPAddressAllow=192.168.1.1/24 not-a-cidr\n",
    )
    .unwrap();
    let found = load_unit_allow(&unit, &dropin);
    match &found {
        UnitAllow::Allows(nets) => {
            assert!(nets.contains("192.168.1.1/24"), "{nets:?}");
            assert!(nets.contains("not-a-cidr"), "{nets:?}");
        }
        other => panic!("{other:?}"),
    }
    assert!(unit_allow_warning(&allow_of("\"192.168.1.0/24\""), &found).is_some());
}

#[test]
fn a_linked_drop_in_is_applied() {
    let (unit, dropin) = tree("unit-link");
    fs::write(&unit, "[Service]\nIPAddressAllow=192.168.0.0/16\n").unwrap();
    let outside = dropin.parent().unwrap().join("outside.conf");
    fs::write(
        &outside,
        "[Service]\nIPAddressAllow=\nIPAddressAllow=127.0.0.1/32\n",
    )
    .unwrap();
    std::os::unix::fs::symlink(&outside, dropin.join("10-link.conf")).unwrap();
    let found = load_unit_allow(&unit, &dropin);
    assert_eq!(found, UnitAllow::Allows(["127.0.0.1/32".to_owned()].into()));
    assert!(unit_allow_warning(&allow_of("\"127.0.0.1/32\""), &found).is_none());
}
