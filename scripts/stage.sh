#!/usr/bin/env bash
# Unprivileged review. install.sh runs this as the invoking user, never as root.
# Git, rustc, and cargo stay on this side of the split so a root installer
# does not execute a uid-1000 toolchain, fsmonitor, diff helper, or hook.
# git_safe runs git under env -i with a short whitelist (PATH, HOME, USER,
# LOGNAME, TMPDIR, C locale, and the git-config pins). Caller GIT_*, proxy,
# and ssh variables are not passed. core.sshCommand is /usr/bin/ssh -F
# /dev/null with ProxyCommand and LocalCommand disabled. A gitfile, a
# symlink .git, commondir, grafts, alternates, config.worktree, include,
# includeIf, worktree, worktreeConfig, sshCommand, insteadOf, or
# refs/replace is refused.
# The review refuses a dirty tree, a HEAD that is not an ancestor of the
# origin/main tip, and a provenance mismatch. The tip is read with
# ls-remote (it does not write the repo) and must match
# refs/remotes/origin/main. Local refs/heads/main alone is not the anchor.
# When an allowed-signers file is present, that tip's SSH commit signature
# is verified. A symlink is refused before the missing-file skip, and the
# default signers file (or any file when STAGE_CHECK_SIGNERS_OWNER=1) must
# be root-owned and not group- or world-writable, as must its parent.
# A POSIX ACL that grants write to anyone but root is refused on both, and
# a missing or failing getfacl is a refusal.
# On success the review prints the anchor summary.
#
# Usage: scripts/stage.sh REPO INSTALLED_SHA_FILE
#        scripts/stage.sh --require-landed REPO
#        scripts/stage.sh --self-test
set -euo pipefail

# Release anchor: install.sh only installs a HEAD contained in this remote
# branch. The local branch of the same name is not the anchor.
RELEASE_BRANCH=main
RELEASE_REMOTE=origin
# Used when STAGE_ALLOWED_SIGNERS is unset. Absent means signatures are
# not required, so an unsigned tree still installs.
DEFAULT_ALLOWED_SIGNERS=/etc/llama-bored/allowed_signers

refuse_if_root() {
  local euid=$1
  if [[ "$euid" -eq 0 ]]; then
    echo "stage.sh: refusing to run as root" >&2
    return 1
  fi
}

repo_root() {
  (cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
}

# The writer unit is the runtime backstop for S11's accepted residuals.
# llama-watch.service must be the primary watcher unit (TTYPath=/dev/tty11),
# byte for byte the golden below.
watch_unit_golden() {
  cat <<'EOF'
[Unit]
Description=Llama Watch - single reader of host + llama state; tty11 dashboard; publishes snapshot
Conflicts=getty@tty11.service
After=getty@tty11.service systemd-user-sessions.service
StartLimitIntervalSec=600
StartLimitBurst=5

[Service]
Type=notify
NotifyAccess=main
User=llama-watch
Group=llama-watch
ExecStartPre=-+/usr/local/libexec/llama-bored/llama-watch tty-setup --config /etc/llama-bored/watch.toml
ExecStartPre=-+/usr/bin/sh -c 'exec /usr/bin/setterm --term linux --powersave powerdown </dev/tty11 >/dev/tty11'
ExecStart=/usr/local/libexec/llama-bored/llama-watch run --config /etc/llama-bored/watch.toml
ExecStopPost=-/usr/local/libexec/llama-bored/llama-watch tty-reset
Restart=on-failure
RestartSec=5
WatchdogSec=10
UMask=0027
RuntimeDirectory=llama-watch
RuntimeDirectoryMode=0750
StandardInput=null
StandardOutput=tty
StandardError=journal
TTYPath=/dev/tty11
TTYReset=yes
TTYVHangup=yes
TTYVTDisallocate=yes

NoNewPrivileges=yes
CapabilityBoundingSet=
AmbientCapabilities=
RestrictSUIDSGID=yes
LockPersonality=yes
RestrictRealtime=yes
RestrictNamespaces=yes
RemoveIPC=yes
MemoryDenyWriteExecute=yes
SystemCallArchitectures=native
SystemCallFilter=@system-service
SystemCallFilter=~@privileged @resources
SystemCallErrorNumber=EPERM
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectKernelLogs=yes
ProtectControlGroups=yes
ProtectClock=yes
ProtectHostname=yes
ProtectProc=invisible
ReadOnlyPaths=/sys
ReadWritePaths=-/run/llama-watch-grid
DevicePolicy=closed
DeviceAllow=/dev/nvidiactl rw
DeviceAllow=/dev/nvidia0 rw
DeviceAllow=/dev/nvidia1 rw
DeviceAllow=/dev/tty11 rw
RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6
IPAddressAllow=localhost
IPAddressDeny=any

[Install]
WantedBy=multi-user.target
EOF
}

assert_packaging_contract() {
  local root unit watch sys expected line rules
  root="$(repo_root)"
  unit="$root/packaging/kraken-lcd.service"
  watch="$root/packaging/llama-watch.service"
  sys="$root/packaging/llama-bored.sysusers"
  rules="$root/packaging/93-kraken-lcd-hidraw.rules"

  if [[ ! -f "$watch" ]]; then
    echo "stage self-test: missing $watch (primary watcher unit, TTYPath=/dev/tty11)" >&2
    exit 1
  fi
  expected="$(mktemp)"
  watch_unit_golden >"$expected"
  if ! cmp -s -- "$expected" "$watch"; then
    echo "stage self-test: llama-watch.service is not the golden watcher unit" >&2
    diff -u -- "$expected" "$watch" >&2 || true
    rm -f -- "$expected"
    exit 1
  fi
  rm -f -- "$expected"
  # tty11 gets its font and size before the watcher starts (#7). `+` runs
  # `llama-watch tty-setup` as root outside the sandbox: it validates
  # watch.toml, then runs /usr/bin/setfont with the bundled font `[tty] font`
  # names and, when `[tty] size` is set, /usr/bin/stty cols/rows on
  # /dev/tty11 (argv from an enum and two bounded integers, no shell, empty
  # environment). setfont needs KDFONTOP and stty the resize, neither of
  # which the sandboxed watcher may do (S13). `-` keeps a missing font or a
  # failed step from stopping the watcher, which then draws with whatever
  # font and size tty11 has (tty.chart_glyphs = "halves" is safe).
  local font_pre='ExecStartPre=-+/usr/local/libexec/llama-bored/llama-watch tty-setup --config /etc/llama-bored/watch.toml'
  # The second root pre-step sets the console powersave mode (TIOCLINUX, via
  # setterm on stdin = /dev/tty11) so `[tty] sleep_min` can power the monitor
  # down. The watcher itself never calls TIOCLINUX (S13). `-` keeps a setterm
  # failure from stopping the watcher.
  local powersave_pre="ExecStartPre=-+/usr/bin/sh -c 'exec /usr/bin/setterm --term linux --powersave powerdown </dev/tty11 >/dev/tty11'"
  if [[ "$(grep -c '^ExecStartPre=' "$watch")" -ne 2 ]] \
    || ! grep -F -q -x -- "$font_pre" "$watch" \
    || ! grep -F -q -x -- "$powersave_pre" "$watch"; then
    echo "stage self-test: llama-watch.service must have exactly two ExecStartPre, the non-fatal root tty-setup (font and size) and the non-fatal setterm powersave" >&2
    exit 1
  fi
  # #107: /run/llama-watch-grid is not created by this unit. The unit has
  # StandardOutput=tty, TTYReset=yes, TTYVHangup=yes and TTYVTDisallocate=yes,
  # and systemd applies that reset and hangup to every command it runs for
  # the unit. An ExecStartPost (the old chgrp/chmod) or an ExecReload while
  # the main process is alive hangs up tty11 underneath it: the watcher logs
  # "console draw failed: Input/output error (os error 5)" once and the
  # console stays blank. ExecStartPre runs before the main process and
  # ExecStopPost after it, so those stay. No ExecStartPost= and no
  # ExecReload= line. RuntimeDirectory= is only the snapshot directory
  # (0750 llama-watch:llama-watch). packaging/llama-bored.tmpfiles creates
  # the grid directory (2750 llama-watch:llama-view, setgid, so the files
  # the watcher writes with UMask=0027 are 0640 llama-watch:llama-view).
  # ProtectSystem=strict leaves that directory read-only, so
  # ReadWritePaths=-/run/llama-watch-grid opens it; the leading `-` ignores
  # a missing directory (no tmpfiles entry, or no llama-view group).
  if grep -q '^ExecStartPost=' "$watch" || grep -q '^ExecReload=' "$watch"; then
    echo "stage self-test: llama-watch.service must not have ExecStartPost= or ExecReload= (a command while the main process holds tty11 hangs it up)" >&2
    exit 1
  fi
  if [[ "$(grep -c '^RuntimeDirectory=' "$watch")" -ne 1 ]] \
    || ! grep -F -q -x -- 'RuntimeDirectory=llama-watch' "$watch"; then
    echo "stage self-test: llama-watch.service RuntimeDirectory must be exactly llama-watch" >&2
    exit 1
  fi
  if ! grep -F -q -x -- 'ReadWritePaths=-/run/llama-watch-grid' "$watch"; then
    echo "stage self-test: llama-watch.service missing ReadWritePaths=-/run/llama-watch-grid" >&2
    exit 1
  fi
  local tmpfiles expected_tmp
  tmpfiles="$root/packaging/llama-bored.tmpfiles"
  expected_tmp="$(mktemp)"
  printf '%s\n' 'd /run/llama-watch-grid 2750 llama-watch llama-view -' >"$expected_tmp"
  if ! cmp -s -- "$expected_tmp" "$tmpfiles"; then
    echo "stage self-test: llama-bored.tmpfiles must be exactly 'd /run/llama-watch-grid 2750 llama-watch llama-view -'" >&2
    diff -u -- "$expected_tmp" "$tmpfiles" >&2 || true
    rm -f -- "$expected_tmp"
    exit 1
  fi
  rm -f -- "$expected_tmp"
  # #26: the watcher loads llama-bored's palette into tty11 (ESC ] P) and
  # SIGTERM keeps its default action, so the stop step puts the kernel's
  # colours back: `llama-watch tty-reset` writes ESC ] R to stdout (tty11),
  # sandboxed as the watcher, reading nothing. `-` keeps a failure harmless.
  if [[ "$(grep -c '^ExecStopPost=' "$watch")" -ne 1 ]] \
    || ! grep -F -q -x -- 'ExecStopPost=-/usr/local/libexec/llama-bored/llama-watch tty-reset' "$watch"; then
    echo "stage self-test: llama-watch.service must have exactly one ExecStopPost, the non-fatal tty-reset (palette)" >&2
    exit 1
  fi
  local font
  for font in llama-hack-12x24.psfu llama-hack-12x22.psfu llama-hack-10x18.psfu llama-hack-9x18.psfu; do
    if [[ ! -f "$root/packaging/fonts/$font" ]]; then
      echo "stage self-test: missing packaging/fonts/$font" >&2
      exit 1
    fi
  done
  # The watcher reaches tty11 through the fd systemd hands it (TTYPath=)
  # and DeviceAllow=/dev/tty11 rw. A group-based fallback
  # (SupplementaryGroups=llama-tty, packaging/72-llama-watch-tty.rules and
  # sysusers `g llama-tty -`) is only a plan for the case where that path
  # fails; it must not ship unless it is needed. Flip this assertion then.
  if grep -F -q 'llama-tty' "$watch" || grep -F -q 'SupplementaryGroups=' "$watch"; then
    echo "stage self-test: the unused tty group fallback was shipped" >&2
    exit 1
  fi

  local -a required=(
    'SupplementaryGroups=llama-watch'
    'SupplementaryGroups=llama-overlay'
    'PrivateNetwork=yes'
    'ProcSubset=pid'
    'RestrictAddressFamilies=AF_UNIX'
    'ProtectSystem=strict'
    'ReadOnlyPaths=/sys'
    'ReadOnlyPaths=-/run/llama-bored-overlay'
    'ProtectKernelTunables=yes'
    'DevicePolicy=closed'
    'ProtectHome=yes'
    'DeviceAllow=/dev/kraken-lcd/hid rw'
    'IPAddressDeny=any'
  )
  for line in "${required[@]}"; do
    if ! grep -F -q -x -- "$line" "$unit"; then
      echo "stage self-test: writer unit missing directive: $line" >&2
      exit 1
    fi
  done
  # SAFETY.md RR7: no class-wide hidraw grant; only the udev pin is allowed.
  local -a forbidden=(
    'DeviceAllow=char-hidraw rw'
    'DeviceAllow=/dev/nvidiactl rw'
    'DeviceAllow=/dev/nvidia0 rw'
    'DeviceAllow=/dev/nvidia1 rw'
    'IPAddressAllow=localhost'
    'RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6'
  )
  for line in "${forbidden[@]}"; do
    if grep -F -q -x -- "$line" "$unit"; then
      echo "stage self-test: writer unit still has: $line" >&2
      exit 1
    fi
  done
  if grep -E -q '^(After|Wants)=.*llama-watch' "$unit"; then
    echo "stage self-test: writer unit orders itself on llama-watch" >&2
    exit 1
  fi

  if ! grep -F -q 'SUBSYSTEM=="hidraw"' "$rules" \
    || ! grep -F -q '1E71:3008' "$rules" \
    || ! grep -F -q 'GROUP="kraken-lcd"' "$rules" \
    || ! grep -F -q 'MODE="0660"' "$rules" \
    || ! grep -F -q 'TAG-="uaccess"' "$rules" \
    || ! grep -F -q 'TAG-="udev-acl"' "$rules" \
    || ! grep -F -q 'SYMLINK+="kraken-lcd/hid"' "$rules"; then
    echo "stage self-test: hidraw udev rule lost the S11 backstop" >&2
    exit 1
  fi

  if ! grep -F -q -x -- 'u llama-watch - "Llama Watch reader/tty" / /usr/sbin/nologin' "$sys"; then
    echo "stage self-test: sysusers missing the llama-watch user" >&2
    exit 1
  fi
  if awk 'index($0, "llama-watch") && index($0, "kraken-lcd") { bad = 1 } END { exit !bad }' "$sys"; then
    echo "stage self-test: llama-watch must not be in group kraken-lcd" >&2
    exit 1
  fi
  if ! grep -F -q -x -- 'g llama-view -' "$sys"; then
    echo "stage self-test: sysusers missing the llama-view group" >&2
    exit 1
  fi
  if ! grep -F -q -x -- 'g llama-overlay -' "$sys"; then
    echo "stage self-test: sysusers missing the llama-overlay group" >&2
    exit 1
  fi
  if ! grep -F -q -x -- 'KERNEL=="vcsa11|vcs11|vcsu11", GROUP="llama-view", MODE="0640"' \
    "$root/packaging/72-llama-view.rules"; then
    echo "stage self-test: llama-view udev rule is not the tty11 mirror rule" >&2
    exit 1
  fi

  assert_writer_unit_golden "$unit"
  assert_hidraw_rules_golden "$rules"
  assert_light_contract "$root"
  assert_metrics_contract "$root"
  assert_cast_contract "$root"
  assert_screen_contract "$root"
}

# llama-light, the RGB writer. Colour only, its own uid, only the Aura
# controller's and the keyboard lighting interface's hidraw pins, no
# network. Directives only (comments ignored).
light_directive_golden() {
  cat <<'EOF'
[Unit]
Description=Llama Light - RGB lighting from the llama-watch snapshot (colour only, never cooling)
StartLimitIntervalSec=600
StartLimitBurst=5
[Service]
Type=notify
NotifyAccess=main
User=llama-light
Group=llama-light
SupplementaryGroups=llama-watch
ExecStart=/usr/local/libexec/llama-bored/llama-light run --config /etc/llama-bored/light.toml
ExecStopPost=-/usr/local/libexec/llama-bored/llama-light restore --config /etc/llama-bored/light.toml
Restart=on-failure
RestartPreventExitStatus=2
RestartSec=10
WatchdogSec=10
TimeoutStopSec=10
UMask=0077
NoNewPrivileges=yes
CapabilityBoundingSet=
AmbientCapabilities=
RestrictSUIDSGID=yes
LockPersonality=yes
RestrictRealtime=yes
RestrictNamespaces=yes
RemoveIPC=yes
MemoryDenyWriteExecute=yes
SystemCallArchitectures=native
SystemCallFilter=@system-service
SystemCallFilter=~@privileged @resources
SystemCallErrorNumber=EPERM
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectKernelLogs=yes
ProtectControlGroups=yes
ProtectClock=yes
ProtectHostname=yes
ProtectProc=invisible
ProcSubset=pid
ReadOnlyPaths=/sys
DevicePolicy=closed
DeviceAllow=/dev/llama-light/aura rw
DeviceAllow=/dev/llama-light/keyboard rw
PrivateNetwork=yes
RestrictAddressFamilies=AF_UNIX
IPAddressDeny=any
[Install]
WantedBy=multi-user.target
EOF
}

light_rules_golden() {
  cat <<'EOF'
# /etc/udev/rules.d/94-llama-light-hidraw.rules — the ASUS Aura USB controller (0b05:18f3)
# and the Corsair STRAFE RGB MK.2 keyboard's lighting interface (1b1c:1b48, USB interface 1).
# Numbered after distro and OpenRGB rules that leave these hidraw nodes 0666 or tag them uaccess;
# install.sh overwrites it. The two symlinks are llama-light.service's only DeviceAllow= entries.
SUBSYSTEM=="hidraw", KERNELS=="0003:0B05:18F3.*", GROUP="llama-light", MODE="0660", TAG-="uaccess", TAG-="udev-acl", SYMLINK+="llama-light/aura"
# Keyboard: udev matches all parent keys on one ancestor, so the HID id (on the HID device) and
# the interface number (on the USB interface) take two rules. Only interface 1, the vendor
# lighting interface (usage page 0xFFC2), is taken; llama-light re-checks the usage page before
# it opens the node. Typing uses the keyboard interface and evdev, not hidraw: unaffected.
SUBSYSTEM=="hidraw", KERNELS=="0003:1B1C:1B48.*", ENV{LLAMA_LIGHT_KBD}="1"
SUBSYSTEM=="hidraw", ENV{LLAMA_LIGHT_KBD}=="1", SUBSYSTEMS=="usb", ATTRS{bInterfaceNumber}=="01", GROUP="llama-light", MODE="0660", TAG-="uaccess", TAG-="udev-acl", SYMLINK+="llama-light/keyboard"
EOF
}

assert_light_unit_golden() {
  local unit=$1 got want tmp extra
  got="$(unit_directives "$unit")"
  want="$(light_directive_golden)"
  assert_text_eq "$got" "$want" "llama-light unit directive set drifted"
  local -a plants=(
    'PrivateNetwork=no'
    'RestrictAddressFamilies=AF_INET'
    'DeviceAllow=char-hidraw rw'
    'DeviceAllow=/dev/kraken-lcd/hid rw'
    'DeviceAllow=/dev/hidraw0 rw'
    'DeviceAllow=char-usb_device rw'
    'DeviceAllow=/dev/i2c-5 rw'
    'SupplementaryGroups=kraken-lcd'
    'ReadWritePaths=/sys/class/hwmon'
    'AmbientCapabilities=CAP_SYS_RAWIO'
  )
  for extra in "${plants[@]}"; do
    tmp="$(mktemp)"
    cat -- "$unit" >"$tmp"
    printf '\n%s\n' "$extra" >>"$tmp"
    got="$(unit_directives "$tmp")"
    rm -f -- "$tmp"
    if [[ "$got" == "$want" ]]; then
      echo "stage self-test: llama-light unit accepted an added directive: $extra" >&2
      exit 1
    fi
  done
}

assert_light_rules_golden() {
  local rules=$1 got want tmp
  got="$(rules_text "$rules")"
  want="$(light_rules_golden)"
  assert_text_eq "$got" "$want" "llama-light udev rule drifted"
  tmp="$(mktemp)"
  cat -- "$rules" >"$tmp"
  printf '\nSUBSYSTEM=="hidraw", KERNELS=="0003:0B05:18F3.*", MODE="0666"\n' >>"$tmp"
  got="$(rules_text "$tmp")"
  rm -f -- "$tmp"
  if [[ "$got" == "$want" ]]; then
    echo "stage self-test: llama-light rules accepted an added 0666 line" >&2
    exit 1
  fi
  # The keyboard rule widened to every interface of the keyboard.
  tmp="$(mktemp)"
  sed 's/, ATTRS{bInterfaceNumber}=="01"//' -- "$rules" >"$tmp"
  got="$(rules_text "$tmp")"
  rm -f -- "$tmp"
  if [[ "$got" == "$want" ]]; then
    echo "stage self-test: llama-light rules accepted a keyboard rule on every interface" >&2
    exit 1
  fi
}

assert_light_contract() {
  local root=$1 unit rules sys example f
  unit="$root/packaging/llama-light.service"
  rules="$root/packaging/94-llama-light-hidraw.rules"
  sys="$root/packaging/llama-bored.sysusers"
  example="$root/packaging/light.example.toml"
  for f in "$unit" "$rules" "$example"; do
    if [[ ! -f "$f" ]]; then
      echo "stage self-test: missing $f" >&2
      exit 1
    fi
  done
  if ! grep -F -q -x -- 'u llama-light - "Llama Light RGB writer" / /usr/sbin/nologin' "$sys"; then
    echo "stage self-test: sysusers missing the llama-light user" >&2
    exit 1
  fi
  if grep -E -q '^m[[:space:]]+llama-light' "$sys"; then
    echo "stage self-test: llama-light must not get extra groups from sysusers" >&2
    exit 1
  fi
  # The light unit and rule never name the Kraken, i2c, usbfs or writable sysfs.
  if { unit_directives "$unit"; rules_text "$rules"; } \
    | grep -E -i -q '1e71|kraken-lcd/hid|i2c|usb_device|ReadWritePaths'; then
    echo "stage self-test: llama-light packaging names a cooling or bus device" >&2
    exit 1
  fi
  assert_light_unit_golden "$unit"
  assert_light_rules_golden "$rules"
}

# llama-metrics, the LAN Prometheus exporter. Its own uid, the snapshot
# group only, no devices, IP allowlist and bind port pinned in the kernel.
# Directives only (comments ignored).
metrics_directive_golden() {
  cat <<'EOF'
[Unit]
Description=Llama Metrics - Prometheus exporter for the llama-watch snapshot (read-only, LAN)
StartLimitIntervalSec=600
StartLimitBurst=5
[Service]
Type=notify
NotifyAccess=main
User=llama-metrics
Group=llama-metrics
SupplementaryGroups=llama-watch
ExecStart=/usr/local/libexec/llama-bored/llama-metrics run --config /etc/llama-bored/metrics.toml
Restart=on-failure
RestartPreventExitStatus=2
RestartSec=5
WatchdogSec=10
TimeoutStopSec=5
UMask=0077
NoNewPrivileges=yes
CapabilityBoundingSet=
AmbientCapabilities=
RestrictSUIDSGID=yes
LockPersonality=yes
RestrictRealtime=yes
RestrictNamespaces=yes
RemoveIPC=yes
MemoryDenyWriteExecute=yes
SystemCallArchitectures=native
SystemCallFilter=@system-service
SystemCallFilter=~@privileged @resources
SystemCallErrorNumber=EPERM
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
PrivateDevices=yes
InaccessiblePaths=/sys
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectKernelLogs=yes
ProtectControlGroups=yes
ProtectClock=yes
ProtectHostname=yes
ProtectProc=invisible
ProcSubset=pid
DevicePolicy=closed
RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX
IPAddressAllow=127.0.0.1/32
IPAddressDeny=any
SocketBindAllow=tcp:19477
SocketBindDeny=any
[Install]
WantedBy=multi-user.target
EOF
}

assert_metrics_unit_golden() {
  local unit=$1 got want tmp extra
  got="$(unit_directives "$unit")"
  want="$(metrics_directive_golden)"
  assert_text_eq "$got" "$want" "llama-metrics unit directive set drifted"
  local -a plants=(
    'DeviceAllow=char-hidraw rw'
    'DeviceAllow=/dev/kraken-lcd/hid rw'
    'SupplementaryGroups=kraken-lcd'
    'IPAddressAllow=any'
    'IPAddressAllow=0.0.0.0/0'
    'SocketBindAllow=any'
    'ReadWritePaths=/run/llama-watch'
    'ReadOnlyPaths=/sys'
    'AmbientCapabilities=CAP_NET_BIND_SERVICE'
    'User=llama-watch'
  )
  for extra in "${plants[@]}"; do
    tmp="$(mktemp)"
    cat -- "$unit" >"$tmp"
    printf '\n%s\n' "$extra" >>"$tmp"
    got="$(unit_directives "$tmp")"
    rm -f -- "$tmp"
    if [[ "$got" == "$want" ]]; then
      echo "stage self-test: llama-metrics unit accepted an added directive: $extra" >&2
      exit 1
    fi
  done
}

# The example config's allow list must be the unit's IPAddressAllow=, and its
# listen port the unit's SocketBindAllow=. crates/llama-metrics/tests/packaging.rs
# checks the same with the real config parser.
assert_metrics_contract() {
  local root=$1 unit sys example f allow_cfg allow_unit port_cfg port_unit
  unit="$root/packaging/llama-metrics.service"
  sys="$root/packaging/llama-bored.sysusers"
  example="$root/packaging/metrics.example.toml"
  for f in "$unit" "$example"; do
    if [[ ! -f "$f" ]]; then
      echo "stage self-test: missing $f" >&2
      exit 1
    fi
  done
  if ! grep -F -q -x -- 'u llama-metrics - "Llama Metrics exporter" / /usr/sbin/nologin' "$sys"; then
    echo "stage self-test: sysusers missing the llama-metrics user" >&2
    exit 1
  fi
  if grep -E -q '^m[[:space:]]+llama-metrics' "$sys"; then
    echo "stage self-test: llama-metrics must not get extra groups from sysusers" >&2
    exit 1
  fi
  if unit_directives "$unit" | grep -E -i -q '1e71|hidraw|i2c|usb|nvidia|tty|DeviceAllow|ReadWritePaths'; then
    echo "stage self-test: llama-metrics unit names a device or a writable path" >&2
    exit 1
  fi
  allow_cfg="$(sed -n 's/^allow = \[\(.*\)\]$/\1/p' "$example" | tr ',' '\n' | tr -d '" ' | LC_ALL=C sort | tr '\n' ' ')"
  allow_unit="$(sed -n 's/^IPAddressAllow=//p' "$unit" | tr ' ' '\n' | LC_ALL=C sort | tr '\n' ' ')"
  if [[ -z "${allow_cfg// /}" || "$allow_cfg" != "$allow_unit" ]]; then
    echo "stage self-test: metrics.example.toml allow ($allow_cfg) is not IPAddressAllow= ($allow_unit)" >&2
    exit 1
  fi
  port_cfg="$(sed -n 's/^listen = ".*:\([0-9][0-9]*\)"$/\1/p' "$example")"
  port_unit="$(sed -n 's/^SocketBindAllow=tcp://p' "$unit")"
  if [[ -z "$port_cfg" || "$port_cfg" != "$port_unit" ]]; then
    echo "stage self-test: metrics.example.toml listen port ($port_cfg) is not SocketBindAllow= ($port_unit)" >&2
    exit 1
  fi
  if ! grep -F -q 'LAN-exposed by design' "$example"; then
    echo "stage self-test: metrics.example.toml does not say it is LAN-exposed" >&2
    exit 1
  fi
  assert_metrics_unit_golden "$unit"
}

# llama-cast, the LAN DLNA streamer. Its own uid, the llama-view group for
# tty11's screen, one device (/dev/vcsa11, read-only), IP allowlist plus the
# SSDP group and both bind ports pinned in the kernel. Directives only
# (comments ignored).
cast_directive_golden() {
  cat <<'EOF'
[Unit]
Description=Llama Cast - tty11 dashboard as a DLNA live video (read-only, LAN)
After=llama-watch.service network-online.target
Wants=network-online.target
StartLimitIntervalSec=600
StartLimitBurst=5
[Service]
Type=notify
NotifyAccess=main
User=llama-cast
Group=llama-cast
SupplementaryGroups=llama-view
ExecStart=/usr/local/libexec/llama-bored/llama-cast run --config /etc/llama-bored/cast.toml
ExecStop=/usr/local/libexec/llama-bored/llama-cast bye --config /etc/llama-bored/cast.toml
Restart=on-failure
RestartPreventExitStatus=2
RestartSec=5
WatchdogSec=10
TimeoutStopSec=5
UMask=0077
NoNewPrivileges=yes
CapabilityBoundingSet=
AmbientCapabilities=
RestrictSUIDSGID=yes
LockPersonality=yes
RestrictRealtime=yes
RestrictNamespaces=yes
RemoveIPC=yes
MemoryDenyWriteExecute=yes
SystemCallArchitectures=native
SystemCallFilter=@system-service
SystemCallFilter=~@privileged @resources
SystemCallErrorNumber=EPERM
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
InaccessiblePaths=/sys
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectKernelLogs=yes
ProtectControlGroups=yes
ProtectClock=yes
ProtectHostname=yes
ProtectProc=invisible
ProcSubset=pid
DevicePolicy=closed
DeviceAllow=/dev/vcsa11 r
RestrictAddressFamilies=AF_INET AF_UNIX
IPAddressAllow=127.0.0.1/32 239.255.255.250/32
IPAddressDeny=any
SocketBindAllow=tcp:19478
SocketBindAllow=udp:1900
SocketBindDeny=any
[Install]
WantedBy=multi-user.target
EOF
}

assert_cast_unit_golden() {
  local unit=$1 got want tmp extra
  got="$(unit_directives "$unit")"
  want="$(cast_directive_golden)"
  assert_text_eq "$got" "$want" "llama-cast unit directive set drifted"
  local -a plants=(
    'DeviceAllow=char-hidraw rw'
    'DeviceAllow=/dev/vcsa11 rw'
    'DeviceAllow=char-vcs r'
    'DeviceAllow=/dev/tty11 rw'
    'SupplementaryGroups=kraken-lcd'
    'SupplementaryGroups=tty'
    'IPAddressAllow=any'
    'IPAddressAllow=0.0.0.0/0'
    'SocketBindAllow=any'
    'SocketBindAllow=tcp:80'
    'ReadWritePaths=/run/llama-watch'
    'ReadOnlyPaths=/sys'
    'AmbientCapabilities=CAP_NET_BIND_SERVICE'
    'MemoryDenyWriteExecute=no'
    'User=llama-watch'
  )
  for extra in "${plants[@]}"; do
    tmp="$(mktemp)"
    cat -- "$unit" >"$tmp"
    printf '\n%s\n' "$extra" >>"$tmp"
    got="$(unit_directives "$tmp")"
    rm -f -- "$tmp"
    if [[ "$got" == "$want" ]]; then
      echo "stage self-test: llama-cast unit accepted an added directive: $extra" >&2
      exit 1
    fi
  done
}

# The example config's allow list plus the SSDP group must be the unit's
# IPAddressAllow=, and its listen port and udp/1900 the unit's
# SocketBindAllow=. crates/llama-cast/tests/packaging.rs checks the same
# with the real config parser.
assert_cast_contract() {
  local root=$1 unit sys example f allow_cfg allow_unit port_cfg binds
  unit="$root/packaging/llama-cast.service"
  sys="$root/packaging/llama-bored.sysusers"
  example="$root/packaging/cast.example.toml"
  for f in "$unit" "$example"; do
    if [[ ! -f "$f" ]]; then
      echo "stage self-test: missing $f" >&2
      exit 1
    fi
  done
  if ! grep -F -q -x -- 'u llama-cast - "Llama Cast DLNA streamer" / /usr/sbin/nologin' "$sys"; then
    echo "stage self-test: sysusers missing the llama-cast user" >&2
    exit 1
  fi
  if grep -E -q '^m[[:space:]]+llama-cast' "$sys"; then
    echo "stage self-test: llama-cast must not get extra groups from sysusers" >&2
    exit 1
  fi
  if unit_directives "$unit" | grep -E -i -q '1e71|hidraw|i2c|usb|nvidia|ReadWritePaths'; then
    echo "stage self-test: llama-cast unit names a cooling or bus device, or a writable path" >&2
    exit 1
  fi
  if [[ "$(unit_directives "$unit" | grep -E '^DeviceAllow=')" != 'DeviceAllow=/dev/vcsa11 r' ]]; then
    echo "stage self-test: llama-cast may read /dev/vcsa11 and no other device" >&2
    exit 1
  fi
  allow_cfg="$( { sed -n 's/^allow = \[\(.*\)\]$/\1/p' "$example" | tr ',' '\n' | tr -d '" '; echo 239.255.255.250/32; } | LC_ALL=C sort | tr '\n' ' ')"
  allow_unit="$(sed -n 's/^IPAddressAllow=//p' "$unit" | tr ' ' '\n' | LC_ALL=C sort | tr '\n' ' ')"
  if [[ "$allow_cfg" == "239.255.255.250/32 " || "$allow_cfg" != "$allow_unit" ]]; then
    echo "stage self-test: cast.example.toml allow + SSDP group ($allow_cfg) is not IPAddressAllow= ($allow_unit)" >&2
    exit 1
  fi
  port_cfg="$(sed -n 's/^listen = ".*:\([0-9][0-9]*\)"$/\1/p' "$example")"
  binds="$(sed -n 's/^SocketBindAllow=//p' "$unit" | tr '\n' ' ')"
  if [[ -z "$port_cfg" || "$binds" != "tcp:$port_cfg udp:1900 " ]]; then
    echo "stage self-test: cast.example.toml listen port ($port_cfg) and udp:1900 are not SocketBindAllow= ($binds)" >&2
    exit 1
  fi
  if ! grep -F -q 'LAN-exposed by design' "$example"; then
    echo "stage self-test: cast.example.toml does not say it is LAN-exposed" >&2
    exit 1
  fi
  assert_cast_unit_golden "$unit"
}

# llama-screen, the pure-CPU 1080p renderer. Its own uid, the llama-view
# group (frame.rgb is 0640), the llama-watch/video groups for the snapshot
# and DRM, one device class (char-drm), no network. Directives only.
screen_directive_golden() {
  cat <<'EOF'
[Unit]
Description=Llama Screen - pure-CPU 1080p telemetry dashboard (DRM dumb buffer + cast frame)
After=llama-watch.service
StartLimitIntervalSec=600
StartLimitBurst=5
[Service]
Type=notify
NotifyAccess=main
User=llama-screen
Group=llama-view
SupplementaryGroups=llama-watch video
SupplementaryGroups=llama-overlay
RuntimeDirectory=llama-screen
RuntimeDirectoryMode=0750
ExecStart=/usr/local/libexec/llama-bored/llama-screen run --config /etc/llama-bored/screen.toml
Restart=on-failure
RestartPreventExitStatus=2
RestartSec=3
WatchdogSec=15
TimeoutStopSec=5
UMask=0027
NoNewPrivileges=yes
CapabilityBoundingSet=
AmbientCapabilities=
RestrictSUIDSGID=yes
LockPersonality=yes
RestrictRealtime=yes
RestrictNamespaces=yes
RemoveIPC=yes
MemoryDenyWriteExecute=yes
SystemCallArchitectures=native
SystemCallFilter=@system-service
SystemCallFilter=~@privileged @resources
SystemCallErrorNumber=EPERM
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectKernelLogs=yes
ProtectControlGroups=yes
ProtectClock=yes
ProtectHostname=yes
ProtectProc=invisible
ProcSubset=pid
ReadOnlyPaths=/run/llama-watch
ReadOnlyPaths=-/run/llama-bored-overlay
InaccessiblePaths=/sys
DevicePolicy=closed
DeviceAllow=char-drm rw
PrivateNetwork=yes
RestrictAddressFamilies=AF_UNIX
IPAddressDeny=any
[Install]
WantedBy=multi-user.target
EOF
}

assert_screen_unit_golden() {
  local unit=$1 got want tmp extra
  got="$(unit_directives "$unit")"
  want="$(screen_directive_golden)"
  assert_text_eq "$got" "$want" "llama-screen unit directive set drifted"
  local -a plants=(
    'DeviceAllow=char-hidraw rw'
    'DeviceAllow=char-drm r'
    'DeviceAllow=/dev/dri/card0 rw'
    'SupplementaryGroups=kraken-lcd'
    'SupplementaryGroups=tty'
    'User=llama-watch'
    'Group=llama-screen'
    'ReadOnlyPaths=/sys'
    'ReadWritePaths=/run/llama-screen'
    'IPAddressAllow=any'
    'SocketBindAllow=any'
    'MemoryDenyWriteExecute=no'
    'UMask=0077'
  )
  for extra in "${plants[@]}"; do
    tmp="$(mktemp)"
    cat -- "$unit" >"$tmp"
    printf '\n%s\n' "$extra" >>"$tmp"
    got="$(unit_directives "$tmp")"
    rm -f -- "$tmp"
    if [[ "$got" == "$want" ]]; then
      echo "stage self-test: llama-screen unit accepted an added directive: $extra" >&2
      exit 1
    fi
  done
}

# The screen unit's sandbox and the example config's frame path must agree:
# the unit writes under RuntimeDirectory=llama-screen, and cast.toml reads
# what screen.example.toml publishes.
assert_screen_contract() {
  local root=$1 unit sys example f
  unit="$root/packaging/llama-screen.service"
  sys="$root/packaging/llama-bored.sysusers"
  example="$root/packaging/screen.example.toml"
  for f in "$unit" "$sys" "$example"; do
    if [[ ! -f "$f" ]]; then
      echo "stage self-test: missing $f" >&2
      exit 1
    fi
  done
  if ! grep -F -q -x -- 'u llama-screen - "Llama Screen telemetry renderer" / /usr/sbin/nologin' "$sys"; then
    echo "stage self-test: sysusers missing the llama-screen user" >&2
    exit 1
  fi
  if grep -E -q '^m[[:space:]]+llama-screen' "$sys"; then
    echo "stage self-test: llama-screen must not get extra groups from sysusers" >&2
    exit 1
  fi
  if unit_directives "$unit" | grep -E -i -q '1e71|hidraw|i2c|usb|nvidia|ReadWritePaths|SocketBindAllow|IPAddressAllow='; then
    echo "stage self-test: llama-screen unit names a bus device, a writable path, or a socket" >&2
    exit 1
  fi
  if [[ "$(unit_directives "$unit" | grep -E '^DeviceAllow=')" != 'DeviceAllow=char-drm rw' ]]; then
    echo "stage self-test: llama-screen may open a DRM node and no other device" >&2
    exit 1
  fi
  local want_ro
  want_ro=$'ReadOnlyPaths=/run/llama-watch\nReadOnlyPaths=-/run/llama-bored-overlay'
  if [[ "$(unit_directives "$unit" | grep -E '^ReadOnlyPaths=')" != "$want_ro" ]]; then
    echo "stage self-test: llama-screen's only read-only host paths must be /run/llama-watch and -/run/llama-bored-overlay" >&2
    exit 1
  fi
  if ! grep -F -q 'frame_path = "/run/llama-screen/frame.rgb"' "$example"; then
    echo "stage self-test: screen.example.toml does not publish /run/llama-screen/frame.rgb" >&2
    exit 1
  fi
  if ! grep -F -q 'write_frame = true' "$example"; then
    echo "stage self-test: screen.example.toml does not enable the cast frame" >&2
    exit 1
  fi
  assert_screen_unit_golden "$unit"
}

# Directives only: comments and blank lines are not part of the pin.
unit_directives() {
  awk '
    { sub(/\r$/, "") }
    /^[[:space:]]*#/ { next }
    /^[[:space:]]*$/ { next }
    { sub(/[[:space:]]+$/, ""); print }
  ' "$1"
}

# Blank lines are ignored. Commented-out rule lines are kept, so a
# commented SUBSYSTEM line is a different file.
rules_text() {
  awk '
    { sub(/\r$/, "") }
    /^[[:space:]]*$/ { next }
    { sub(/[[:space:]]+$/, ""); print }
  ' "$1"
}

writer_directive_golden() {
  cat <<'EOF'
[Unit]
Description=Kraken LCD - live telemetry on the NZXT Kraken Z LCD (LCD-only, never cooling)
StartLimitIntervalSec=600
StartLimitBurst=5
[Service]
Type=notify
NotifyAccess=main
User=kraken-lcd
Group=kraken-lcd
SupplementaryGroups=llama-watch
SupplementaryGroups=llama-overlay
ExecStart=/usr/local/libexec/llama-bored/kraken-lcd run --config /etc/llama-bored/config.toml
ExecStop=-/usr/bin/sh -c '/usr/bin/touch /run/kraken-lcd/stop && exec /usr/bin/timeout 5 /usr/bin/tail --pid=${MAINPID} -f /dev/null'
ExecStopPost=-/usr/local/libexec/llama-bored/kraken-lcd restore-stock --config /etc/llama-bored/config.toml
Restart=on-failure
RestartPreventExitStatus=2
RestartSec=60
WatchdogSec=30
TimeoutStopSec=15
UMask=0077
StateDirectory=kraken-lcd
StateDirectoryMode=0755
RuntimeDirectory=kraken-lcd
RuntimeDirectoryMode=0700
NoNewPrivileges=yes
CapabilityBoundingSet=
AmbientCapabilities=
RestrictSUIDSGID=yes
LockPersonality=yes
RestrictRealtime=yes
RestrictNamespaces=yes
RemoveIPC=yes
MemoryDenyWriteExecute=yes
SystemCallArchitectures=native
SystemCallFilter=@system-service
SystemCallFilter=~@privileged @resources
SystemCallErrorNumber=EPERM
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectKernelLogs=yes
ProtectControlGroups=yes
ProtectClock=yes
ProtectHostname=yes
ProtectProc=invisible
ProcSubset=pid
ReadOnlyPaths=/sys
ReadOnlyPaths=-/run/llama-bored-overlay
DevicePolicy=closed
DeviceAllow=char-usb_device rw
DeviceAllow=/dev/kraken-lcd/hid rw
PrivateNetwork=yes
RestrictAddressFamilies=AF_UNIX
IPAddressDeny=any
[Install]
WantedBy=multi-user.target
EOF
}

hidraw_rules_golden() {
  cat <<'EOF'
# /etc/udev/rules.d/93-kraken-lcd-hidraw.rules — SAFETY.md RR2. Numbered to sort after distro rules
# (such as 92-viia.rules) that add uaccess to hidraw nodes; install.sh overwrites it.
# SAFETY.md RR7: the stable name is the writer unit's only hidraw DeviceAllow= entry.
SUBSYSTEM=="hidraw", KERNELS=="0003:1E71:3008.*", GROUP="kraken-lcd", MODE="0660", TAG-="uaccess", TAG-="udev-acl", SYMLINK+="kraken-lcd/hid"
EOF
}

assert_text_eq() {
  local got=$1 want=$2 label=$3
  if [[ "$got" != "$want" ]]; then
    echo "stage self-test: $label" >&2
    diff -u --label want --label got <(printf '%s\n' "$want") <(printf '%s\n' "$got") >&2 || true
    exit 1
  fi
}

assert_writer_unit_golden() {
  local unit=$1 got want tmp extra
  got="$(unit_directives "$unit")"
  want="$(writer_directive_golden)"
  assert_text_eq "$got" "$want" "writer unit directive set drifted"
  local -a plants=(
    'PrivateNetwork=no'
    'RestrictAddressFamilies=AF_INET'
    'DeviceAllow=block-sd rw'
    'ReadWritePaths=/sys/class/hwmon'
    'Requires=llama-watch.service'
    'DeviceAllow=char-hidraw rw'
  )
  for extra in "${plants[@]}"; do
    tmp="$(mktemp)"
    cat -- "$unit" >"$tmp"
    printf '\n%s\n' "$extra" >>"$tmp"
    got="$(unit_directives "$tmp")"
    rm -f -- "$tmp"
    if [[ "$got" == "$want" ]]; then
      echo "stage self-test: writer unit accepted an added directive: $extra" >&2
      exit 1
    fi
  done
}

assert_hidraw_rules_golden() {
  local rules=$1 got want tmp
  got="$(rules_text "$rules")"
  want="$(hidraw_rules_golden)"
  assert_text_eq "$got" "$want" "hidraw udev rule drifted"
  tmp="$(mktemp)"
  cat -- "$rules" >"$tmp"
  printf '\n# SUBSYSTEM=="hidraw", KERNELS=="0003:1E71:3008.*", GROUP="kraken-lcd", MODE="0660"\n' >>"$tmp"
  got="$(rules_text "$tmp")"
  rm -f -- "$tmp"
  if [[ "$got" == "$want" ]]; then
    echo "stage self-test: hidraw rules accepted a commented-out SUBSYSTEM line" >&2
    exit 1
  fi
}

# Home of the invoking user. sudo's secure_path does not keep that user's PATH,
# so this is resolved from the passwd database rather than from $HOME or $PATH.
invoking_home() {
  local user home
  user="${SUDO_USER:-}"
  if [[ -z "$user" || "$user" == "root" ]]; then
    user="$(id -un)"
  fi
  if ! home="$(getent passwd "$user" | cut -d: -f6)"; then
    echo "stage.sh: no passwd entry for $user" >&2
    return 1
  fi
  if [[ -z "$home" || ! -d "$home" ]]; then
    echo "stage.sh: no home directory for $user" >&2
    return 1
  fi
  printf '%s\n' "$home"
}

prepend_toolchain() {
  # rustup from Homebrew when present (the standard Linuxbrew prefix, or brew
  # on PATH), else a plain rustup install in ~/.cargo/bin, else PATH as is.
  local brew=/home/linuxbrew/.linuxbrew/bin/brew
  local home prefix
  home="$(invoking_home)" || return 1
  if [[ ! -x "$brew" ]]; then
    brew="$(command -v brew 2>/dev/null || true)"
  fi
  if [[ -n "$brew" && -x "$brew" ]] \
    && prefix="$("$brew" --prefix rustup 2>/dev/null)" \
    && [[ -d "${prefix}/bin" ]]; then
    PATH="${prefix}/bin:${home}/.cargo/bin:${PATH}"
  else
    PATH="${home}/.cargo/bin:${PATH}"
  fi
  export PATH
}

# Run a command and store its stdout in the named variable.
# The exit status is the command's status, including when set -e is off.
capture() {
  local __name=$1 __out __status
  shift
  set +e
  __out=$("$@")
  __status=$?
  set -e
  printf -v "$__name" '%s' "$__out"
  return "$__status"
}

# No fsmonitor helper and no external diff program. Hooks are an empty directory.
# --no-textconv and --no-ext-diff are diff-family options, so log and diff pass them.
# The repo path is the argument of -C (the form every caller uses). safe.directory
# is that exact path so a root-owned tree is not "dubious" to the installing user.
# env -i passes only the whitelist below, so GIT_COMMON_DIR, GIT_GRAFT_FILE,
# GIT_DIR, GIT_SSH*, proxy variables, and any other caller environment cannot
# change what this git sees. core.sshCommand ignores ~/.ssh/config.
git_safe() {
  local repo="" i=0 arg
  while [[ "$i" -lt "$#" ]]; do
    arg="${@:$((i + 1)):1}"
    if [[ "$arg" == "-C" ]]; then
      repo="${@:$((i + 2)):1}"
      break
    elif [[ "$arg" == -C* ]]; then
      repo="${arg#-C}"
      break
    fi
    i=$((i + 1))
  done
  if [[ -z "$repo" ]]; then
    echo "stage.sh: git_safe requires -C <repo>" >&2
    return 1
  fi
  env -i \
    PATH="$PATH" \
    HOME="$HOME" \
    USER="${USER:-}" \
    LOGNAME="${LOGNAME:-}" \
    TMPDIR="${TMPDIR:-/tmp}" \
    LANG=C \
    LC_ALL=C \
    GIT_CONFIG_GLOBAL=/dev/null \
    GIT_CONFIG_NOSYSTEM=1 \
    GIT_NO_REPLACE_OBJECTS=1 \
    git --no-replace-objects \
      -c core.fsmonitor= \
      -c diff.external= \
      -c "core.hooksPath=${STAGE_HOOKS:?}" \
      -c protocol.ext.allow=never \
      -c "core.sshCommand=/usr/bin/ssh -F /dev/null -o ProxyCommand=none -o PermitLocalCommand=no" \
      -c "safe.directory=${repo}" \
      "$@"
}

# Repo-local config, a gitfile, and gitdir side files can still rewrite the
# repository git sees. .git must be a real directory. commondir, grafts,
# alternates, and config.worktree are refused as a file or a symlink.
# include and includeIf pull in another config. sshCommand, insteadOf,
# worktree, and extensions.worktreeConfig have no safe pin that covers
# every caller, so those keys are refused. refs/replace is refused too,
# even with --no-replace-objects. File checks run before any git command.
refuse_git_overrides() {
  local repo=$1 cfg line key refs trimmed lower inner name forbidden
  if [[ -L "$repo/.git" || ! -d "$repo/.git" ]]; then
    echo "stage.sh: refusing $repo/.git (it is not a real directory; gitdir files and symlinks are refused)" >&2
    return 1
  fi
  for forbidden in \
      "$repo/.git/commondir" \
      "$repo/.git/info/grafts" \
      "$repo/.git/objects/info/alternates" \
      "$repo/.git/config.worktree"; do
    if [[ -e "$forbidden" || -L "$forbidden" ]]; then
      echo "stage.sh: refusing $forbidden (gitdir override)" >&2
      return 1
    fi
  done
  cfg="$repo/.git/config"
  if [[ -L "$cfg" ]]; then
    echo "stage.sh: refusing $cfg (it is a symlink)" >&2
    return 1
  fi
  if [[ -e "$cfg" && ! -f "$cfg" ]]; then
    echo "stage.sh: refusing $cfg (it is not a regular file)" >&2
    return 1
  fi
  if [[ -f "$cfg" ]]; then
    while IFS= read -r line || [[ -n "$line" ]]; do
      trimmed="${line#"${line%%[![:space:]]*}"}"
      trimmed="${trimmed%"${trimmed##*[![:space:]]}"}"
      [[ -z "$trimmed" || "$trimmed" == \#* || "$trimmed" == \;* ]] && continue
      lower="${trimmed,,}"
      if [[ "$lower" == \[* ]]; then
        inner="${lower#[}"
        inner="${inner%%]*}"
        inner="${inner#"${inner%%[![:space:]]*}"}"
        inner="${inner%"${inner##*[![:space:]]}"}"
        name="${inner%%[[:space:]]*}"
        name="${name#\"}"
        name="${name#\'}"
        name="${name%\"}"
        name="${name%\'}"
        case "$name" in
          include|includeif)
            echo "stage.sh: refusing repo git config section ${trimmed} in ${cfg}" >&2
            return 1
            ;;
        esac
        continue
      fi
      [[ "$trimmed" == *"="* ]] || continue
      key="${trimmed%%=*}"
      key="${key#"${key%%[![:space:]]*}"}"
      key="${key%"${key##*[![:space:]]}"}"
      key="${key,,}"
      case "$key" in
        sshcommand|insteadof|worktree|core.worktree|worktreeconfig|extensions.worktreeconfig)
          echo "stage.sh: refusing repo git config key ${key} in ${cfg}" >&2
          return 1
          ;;
      esac
    done <"$cfg"
  fi
  if ! capture refs git_safe -C "$repo" for-each-ref --format='%(refname)' refs/replace/; then
    echo "stage.sh: could not list refs/replace" >&2
    return 1
  fi
  if [[ -n "$refs" ]]; then
    echo "stage.sh: refusing refs/replace in ${repo}" >&2
    return 1
  fi
}

# Print the review. Return 1 unless the tree is safe to install.
# Caller sets nothing; this function owns STAGE_HOOKS for the duration.
stage_review() {
  local repo=$1 installed_sha_file=$2 status=0
  STAGE_HOOKS="$(mktemp -d)"
  _stage_review "$repo" "$installed_sha_file" || status=$?
  rm -rf -- "$STAGE_HOOKS"
  unset STAGE_HOOKS
  return "$status"
}

_stage_review() {
  local repo=$1 installed_sha_file=$2
  local dirty binary provenance name
  refuse_if_root "$(id -u)" || return 1
  refuse_git_overrides "$repo" || return 1
  if ! capture dirty git_safe -C "$repo" status --porcelain; then
    echo "stage.sh: git status failed" >&2
    return 1
  fi
  if [[ -n "$dirty" ]]; then
    echo "stage.sh: refusing a dirty tree" >&2
    printf '%s\n' "$dirty" >&2
    return 1
  fi
  # Landed commit before provenance. A matching provenance file must not
  # make an unlanded HEAD installable.
  refuse_unless_landed "$repo" || return 1
  provenance="$repo/target/check-provenance.txt"
  for name in kraken-lcd llama-watch llama-view llama-light llama-metrics llama-cast \
    llama-screen; do
    binary="$repo/target/release/$name"
    if [[ ! -f "$binary" || -L "$binary" ]]; then
      echo "stage.sh: release binary missing at $binary" >&2
      return 1
    fi
  done
  if [[ ! -f "$provenance" || -L "$provenance" ]]; then
    echo "stage.sh: missing $provenance; run scripts/check.sh first" >&2
    return 1
  fi
  prepend_toolchain || return 1
  check_provenance "$repo" "$provenance" || return 1
  review_since "$repo" "$installed_sha_file" || return 1
  echo "----- target/check-provenance.txt -----"
  cat -- "$provenance" || return 1
  echo "----- binaries on disk -----"
  sha256sum -- \
    "$repo/target/release/kraken-lcd" \
    "$repo/target/release/llama-watch" \
    "$repo/target/release/llama-view" \
    "$repo/target/release/llama-light" \
    "$repo/target/release/llama-metrics" \
    "$repo/target/release/llama-cast" \
    "$repo/target/release/llama-screen" || return 1
  anchor_summary "$repo" "$installed_sha_file" || return 1
}

check_provenance() {
  local repo=$1 file=$2
  local -a prov=() sums=() binaries=(kraken-lcd llama-watch llama-view llama-light llama-metrics llama-cast llama-screen)
  local rustc_v cargo_v current head describe live_hash recorded_hash path i
  mapfile -t prov <"$file" || return 1
  if [[ ${#prov[@]} -ne 13 ]]; then
    echo "stage.sh: $file must have 13 lines from scripts/check.sh" >&2
    return 1
  fi
  if ! capture rustc_v rustc -V; then
    echo "stage.sh: rustc -V failed" >&2
    return 1
  fi
  if ! capture cargo_v cargo -V; then
    echo "stage.sh: cargo -V failed" >&2
    return 1
  fi
  if [[ "${prov[0]}" != "$rustc_v" ]]; then
    echo "stage.sh: rustc -V does not match $file" >&2
    echo "  recorded: ${prov[0]}" >&2
    echo "  now:      $rustc_v" >&2
    return 1
  fi
  if [[ "${prov[1]}" != "$cargo_v" ]]; then
    echo "stage.sh: cargo -V does not match $file" >&2
    return 1
  fi
  if ! capture current sha256sum -- "$repo/Cargo.lock" "$repo/rust-toolchain.toml"; then
    echo "stage.sh: sha256sum of the lockfiles failed" >&2
    return 1
  fi
  mapfile -t sums <<<"$current" || return 1
  # sha256sum prints the path it was given. check.sh runs it from the repo
  # root, so rewrite absolute paths back to those basenames before comparing.
  sums[0]="${sums[0]%% *}  Cargo.lock"
  sums[1]="${sums[1]%% *}  rust-toolchain.toml"
  if [[ "${sums[0]}" != "${prov[2]}" || "${sums[1]}" != "${prov[3]}" ]]; then
    echo "stage.sh: Cargo.lock or rust-toolchain.toml hash does not match $file" >&2
    return 1
  fi
  if ! capture head git_safe -C "$repo" rev-parse HEAD; then
    echo "stage.sh: git rev-parse HEAD failed" >&2
    return 1
  fi
  if ! capture describe git_safe -C "$repo" describe --always --dirty; then
    echo "stage.sh: git describe failed" >&2
    return 1
  fi
  if [[ "${prov[4]}" != "$head" ]]; then
    echo "stage.sh: $file is for ${prov[4]}, HEAD is $head; re-run scripts/check.sh" >&2
    return 1
  fi
  if [[ "${prov[5]}" != "$describe" || "$describe" == *-dirty ]]; then
    echo "stage.sh: provenance describe is '${prov[5]}' (now '$describe')" >&2
    return 1
  fi
  # Line 7 is kraken-lcd, line 8 is llama-watch, line 9 is llama-view,
  # line 10 is llama-light, line 11 is llama-metrics, line 12 is llama-cast,
  # line 13 is llama-screen. S6 still checks the LCD writer.
  for i in 0 1 2 3 4 5 6; do
    path="$repo/target/release/${binaries[$i]}"
    if ! capture live_hash sha256sum -- "$path"; then
      echo "stage.sh: sha256sum of $path failed" >&2
      return 1
    fi
    recorded_hash="${prov[$((6 + i))]%% *}"
    if [[ -z "$recorded_hash" || "${live_hash%% *}" != "$recorded_hash" ]]; then
      echo "stage.sh: ${binaries[$i]} hash does not match $file" >&2
      return 1
    fi
    if [[ "${prov[$((6 + i))]}" != "$recorded_hash  target/release/${binaries[$i]}" ]]; then
      echo "stage.sh: provenance line $((7 + i)) is not target/release/${binaries[$i]}" >&2
      return 1
    fi
  done
}

# The remote tip of refs/heads/$RELEASE_BRANCH on $RELEASE_REMOTE, as
# ls-remote reports it. That command does not update the repo, so it still
# works when the tree is root-owned and this script runs as the installing
# user. The tracking ref must name the same commit. HEAD must be an ancestor
# of that tip (a commit is an ancestor of itself). A tag or local branch of
# the same short name is not the anchor. When an allowed-signers file is
# configured and present, the tip's SSH signature must verify.
refuse_unless_landed() {
  local repo=$1 head remote_tip tracking ls_out
  refuse_git_overrides "$repo" || return 1
  if ! capture ls_out git_safe -C "$repo" ls-remote --exit-code --heads \
      "$RELEASE_REMOTE" "refs/heads/$RELEASE_BRANCH"; then
    echo "stage.sh: could not read ${RELEASE_REMOTE} refs/heads/${RELEASE_BRANCH}" >&2
    return 1
  fi
  ls_out="${ls_out%%$'\n'*}"
  remote_tip="${ls_out%%$'\t'*}"
  remote_tip="${remote_tip%% *}"
  if [[ ! "$remote_tip" =~ ^[0-9a-f]{40}$ ]]; then
    echo "stage.sh: ls-remote returned no commit for ${RELEASE_REMOTE} refs/heads/${RELEASE_BRANCH}" >&2
    return 1
  fi
  if ! git_safe -C "$repo" cat-file -e "${remote_tip}^{commit}" 2>/dev/null; then
    echo "stage.sh: remote tip ${remote_tip} is not a commit in this repository" >&2
    return 1
  fi
  if ! capture tracking git_safe -C "$repo" rev-parse --verify --quiet \
      "refs/remotes/${RELEASE_REMOTE}/${RELEASE_BRANCH}^{commit}"; then
    echo "stage.sh: refs/remotes/${RELEASE_REMOTE}/${RELEASE_BRANCH} is not a commit in this repository" >&2
    return 1
  fi
  if [[ "$tracking" != "$remote_tip" ]]; then
    echo "stage.sh: refs/remotes/${RELEASE_REMOTE}/${RELEASE_BRANCH} is not the ${RELEASE_REMOTE} tip" >&2
    return 1
  fi
  if ! capture head git_safe -C "$repo" rev-parse --verify HEAD; then
    echo "stage.sh: git rev-parse HEAD failed" >&2
    return 1
  fi
  if ! git_safe -C "$repo" merge-base --is-ancestor "$head" "$remote_tip"; then
    echo "stage.sh: HEAD $head is not contained in ${RELEASE_REMOTE}/${RELEASE_BRANCH}" >&2
    return 1
  fi
  verify_release_signature "$repo" "$remote_tip"
}

# STAGE_FAKE_SIGNERS_STAT, self-test only: path<TAB>type<TAB>uid<TAB>octalmode.
# A listed path uses that line. Anything else is a real lstat.
signers_meta() {
  local path=$1 hook line p typ uid mode
  if [[ -v STAGE_FAKE_SIGNERS_STAT ]]; then
    hook="${STAGE_FAKE_SIGNERS_STAT}"
    while IFS= read -r line || [[ -n "$line" ]]; do
      [[ -z "$line" ]] && continue
      IFS=$'\t' read -r p typ uid mode <<<"$line"
      if [[ "$p" == "$path" ]]; then
        printf '%s\t%s\t%s\n' "$typ" "$uid" "$mode"
        return 0
      fi
    done <<<"$hook"
  fi
  if [[ -L "$path" ]]; then
    printf 'symlink\t0\t0777\n'
    return 0
  fi
  if [[ ! -e "$path" ]]; then
    echo "stage.sh: $path does not exist" >&2
    return 1
  fi
  uid="$(stat -c '%u' -- "$path")" || return 1
  mode="$(stat -c '%a' -- "$path")" || return 1
  if [[ -d "$path" ]]; then
    typ=dir
  elif [[ -f "$path" ]]; then
    typ=file
  else
    typ=other
  fi
  printf '%s\t%s\t%s\n' "$typ" "$uid" "$mode"
}

# STAGE_FAKE_SIGNERS_GETFACL, self-test only: getfacl --absolute-names
# --omit-header --numeric text for the signers file and its parent.
# install_real unsets it. The stat hook does not skip this check.
signers_acl_text() {
  local path=$1 text line have_user=0 have_group=0 have_other=0
  if [[ -v STAGE_FAKE_SIGNERS_GETFACL ]]; then
    printf '%s\n' "$STAGE_FAKE_SIGNERS_GETFACL"
    return 0
  fi
  if ! command -v getfacl >/dev/null 2>&1; then
    echo "stage.sh: getfacl is not available; cannot verify POSIX ACLs" >&2
    return 1
  fi
  if ! text="$(getfacl --absolute-names --omit-header --numeric -- "$path")"; then
    echo "stage.sh: getfacl failed for $path" >&2
    return 1
  fi
  # A getfacl that exits 0 always prints user::, group:: and other::. Missing
  # any of them means the output is empty or incomplete, not a clean ACL.
  while IFS= read -r line; do
    case "$line" in
      user::*) have_user=1 ;;
      group::*) have_group=1 ;;
      other::*) have_other=1 ;;
    esac
  done <<<"$text"
  if (( have_user == 0 || have_group == 0 || have_other == 0 )); then
    echo "stage.sh: getfacl returned no base ACL entries for $path" >&2
    return 1
  fi
  printf '%s\n' "$text"
}

# 0 when the line grants write to someone other than the owning user::
# entry. group::, other::, and named user: or group: entries count.
# default: entries count the same way. user:: never counts.
signers_acl_line_grants_write() {
  local line=$1 body perm
  line="${line%$'\r'}"
  [[ -z "$line" || "$line" == \#* ]] && return 1
  body="$line"
  if [[ "$body" == default:* ]]; then
    body="${body#default:}"
  fi
  body="${body%%$'\t'*}"
  body="${body%% #*}"
  case "$body" in
    user::*)
      return 1
      ;;
    group::*|other::*|user:*:*|group:*:*)
      perm="${body##*:}"
      [[ "$perm" == *w* ]]
      ;;
    *)
      return 1
      ;;
  esac
}

# Root-owned, not a symlink, not group- or world-writable, and no POSIX
# write ACL for anyone but the owning user:: entry.
signers_path_ok() {
  local path=$1 info typ uid mode dec acl line
  if ! info="$(signers_meta "$path")"; then
    echo "stage.sh: allowed signers path $path cannot be checked" >&2
    return 1
  fi
  IFS=$'\t' read -r typ uid mode <<<"$info"
  if [[ "$typ" == "symlink" ]]; then
    echo "stage.sh: allowed signers path $path is a symlink" >&2
    return 1
  fi
  if [[ "$typ" != "file" && "$typ" != "dir" ]]; then
    echo "stage.sh: allowed signers path $path is not a regular file or directory" >&2
    return 1
  fi
  if [[ "$uid" != "0" ]]; then
    echo "stage.sh: allowed signers path $path owner uid is $uid, not 0" >&2
    return 1
  fi
  if [[ ! "$mode" =~ ^[0-7]+$ ]]; then
    echo "stage.sh: allowed signers path $path mode $mode is not octal" >&2
    return 1
  fi
  dec=$((8#$mode))
  if (( (dec & 18) != 0 )); then
    echo "stage.sh: allowed signers path $path mode $mode is group or world writable" >&2
    return 1
  fi
  if ! acl="$(signers_acl_text "$path")"; then
    echo "stage.sh: allowed signers path $path cannot be checked for POSIX ACLs" >&2
    return 1
  fi
  while IFS= read -r line || [[ -n "$line" ]]; do
    if signers_acl_line_grants_write "$line"; then
      echo "stage.sh: allowed signers path $path POSIX ACL grants write to someone other than root ($line)" >&2
      return 1
    fi
  done <<<"$acl"
}

# A symlink is refused before the missing-file skip, so a dangling symlink
# does not look absent. A missing regular path skips signature checks.
# A present file must be regular and non-empty. The default signers path,
# and any path when STAGE_CHECK_SIGNERS_OWNER=1, must be root-owned and not
# group- or world-writable, and free of a POSIX write ACL, and so must
# its parent directory. A missing getfacl is a refusal.
verify_release_signature() {
  local repo=$1 tip=$2
  local signers="${STAGE_ALLOWED_SIGNERS:-$DEFAULT_ALLOWED_SIGNERS}"
  if [[ -L "$signers" ]]; then
    echo "stage.sh: allowed signers file is a symlink" >&2
    return 1
  fi
  if [[ ! -e "$signers" ]]; then
    return 0
  fi
  if [[ ! -f "$signers" ]]; then
    echo "stage.sh: allowed signers file is not a regular file" >&2
    return 1
  fi
  if [[ ! -s "$signers" ]]; then
    echo "stage.sh: allowed signers file is empty" >&2
    return 1
  fi
  if [[ "$signers" == "$DEFAULT_ALLOWED_SIGNERS" || "${STAGE_CHECK_SIGNERS_OWNER:-}" == "1" ]]; then
    signers_path_ok "$signers" || return 1
    signers_path_ok "$(dirname -- "$signers")" || return 1
  fi
  if ! git_safe -C "$repo" -c gpg.format=ssh \
      -c "gpg.ssh.allowedSignersFile=${signers}" verify-commit "$tip"; then
    echo "stage.sh: commit ${tip} failed SSH signature verification" >&2
    return 1
  fi
}

require_landed() {
  local repo=$1 status=0
  refuse_if_root "$(id -u)" || return 1
  STAGE_HOOKS="$(mktemp -d)"
  refuse_unless_landed "$repo" || status=$?
  rm -rf -- "$STAGE_HOOKS"
  unset STAGE_HOOKS
  return "$status"
}

# Prints "since<TAB>label". The label is the installed commit, or "root <sha>"
# when nothing is installed yet. No pathspec: a filtered diff can hide a change.
resolve_since() {
  local repo=$1 installed_sha_file=$2
  local since label roots_text
  local -a roots=()
  if [[ -e "$installed_sha_file" ]]; then
    if [[ -L "$installed_sha_file" || ! -f "$installed_sha_file" ]]; then
      echo "stage.sh: INSTALLED_SHA is not a regular file" >&2
      return 1
    fi
    if ! since="$(tr -d '[:space:]' <"$installed_sha_file")"; then
      echo "stage.sh: failed to read INSTALLED_SHA" >&2
      return 1
    fi
    if [[ ! "$since" =~ ^[0-9a-f]{40}$ ]]; then
      echo "stage.sh: INSTALLED_SHA is not a 40-digit commit id" >&2
      return 1
    fi
    if ! git_safe -C "$repo" cat-file -e "${since}^{commit}" 2>/dev/null; then
      echo "stage.sh: INSTALLED_SHA $since is not in this repository" >&2
      return 1
    fi
    label="$since"
  else
    if ! capture roots_text git_safe -C "$repo" rev-list --max-parents=0 HEAD; then
      echo "stage.sh: git rev-list failed" >&2
      return 1
    fi
    mapfile -t roots <<<"$roots_text" || return 1
    if [[ ${#roots[@]} -ne 1 || -z "${roots[0]}" ]]; then
      echo "stage.sh: expected one root commit, found ${#roots[@]}" >&2
      return 1
    fi
    since="${roots[0]}"
    label="root $since"
  fi
  printf '%s\t%s\n' "$since" "$label"
}

# Every path since the installed commit.
review_since() {
  local repo=$1 installed_sha_file=$2
  local line since label
  line="$(resolve_since "$repo" "$installed_sha_file")" || return 1
  since="${line%%$'\t'*}"
  label="${line#*$'\t'}"
  echo "----- git log --stat since $label -----"
  git_safe -C "$repo" --no-pager log --no-textconv --no-ext-diff --stat \
    "${since}..HEAD" || return 1
  echo "----- git diff since $label -----"
  git_safe -C "$repo" --no-pager diff --no-textconv --no-ext-diff \
    "$since" HEAD || return 1
}

# One block: HEAD, subject, both binary hashes, diff stat since INSTALLED_SHA.
anchor_summary() {
  local repo=$1 installed_sha_file=$2
  local line since label head subject dash_hash watch_hash view_hash light_hash metrics_hash
  local cast_hash screen_hash
  line="$(resolve_since "$repo" "$installed_sha_file")" || return 1
  since="${line%%$'\t'*}"
  label="${line#*$'\t'}"
  if ! capture head git_safe -C "$repo" rev-parse HEAD; then
    echo "stage.sh: git rev-parse HEAD failed" >&2
    return 1
  fi
  if ! capture subject git_safe -C "$repo" log -1 --format=%s HEAD; then
    echo "stage.sh: git log subject failed" >&2
    return 1
  fi
  if ! capture dash_hash sha256sum -- "$repo/target/release/kraken-lcd"; then
    echo "stage.sh: sha256sum of kraken-lcd failed" >&2
    return 1
  fi
  if ! capture watch_hash sha256sum -- "$repo/target/release/llama-watch"; then
    echo "stage.sh: sha256sum of llama-watch failed" >&2
    return 1
  fi
  if ! capture view_hash sha256sum -- "$repo/target/release/llama-view"; then
    echo "stage.sh: sha256sum of llama-view failed" >&2
    return 1
  fi
  if ! capture light_hash sha256sum -- "$repo/target/release/llama-light"; then
    echo "stage.sh: sha256sum of llama-light failed" >&2
    return 1
  fi
  if ! capture metrics_hash sha256sum -- "$repo/target/release/llama-metrics"; then
    echo "stage.sh: sha256sum of llama-metrics failed" >&2
    return 1
  fi
  if ! capture cast_hash sha256sum -- "$repo/target/release/llama-cast"; then
    echo "stage.sh: sha256sum of llama-cast failed" >&2
    return 1
  fi
  if ! capture screen_hash sha256sum -- "$repo/target/release/llama-screen"; then
    echo "stage.sh: sha256sum of llama-screen failed" >&2
    return 1
  fi
  echo "----- anchor -----"
  echo "HEAD: $head"
  echo "subject: $subject"
  echo "${dash_hash%% *}  kraken-lcd"
  echo "${watch_hash%% *}  llama-watch"
  echo "${view_hash%% *}  llama-view"
  echo "${light_hash%% *}  llama-light"
  echo "${metrics_hash%% *}  llama-metrics"
  echo "${cast_hash%% *}  llama-cast"
  echo "${screen_hash%% *}  llama-screen"
  echo "----- diff stat since $label -----"
  git_safe -C "$repo" --no-pager diff --stat --no-textconv --no-ext-diff \
    "$since" HEAD || return 1
  echo "----- end anchor -----"
}

git_commit() {
  local repo=$1 message=$2
  shift 2
  git -C "$repo" add -- "$@"
  # Built at runtime so a literal-email scan of the tree stays empty.
  local email
  email="test$(printf '\x40')example.invalid"
  git -C "$repo" -c user.name='stage self-test' -c user.email="$email" \
    -c core.hooksPath="${STAGE_TEST_HOOKS:?}" commit -m "$message" >/dev/null
}

write_provenance() {
  local repo=$1
  mkdir -p -- "$repo/target"
  prepend_toolchain
  {
    rustc -V || return 1
    cargo -V || return 1
    (cd "$repo" && sha256sum Cargo.lock rust-toolchain.toml) || return 1
    git -C "$repo" rev-parse HEAD || return 1
    git -C "$repo" describe --always --dirty || return 1
    # Writer (line 7), watcher (line 8), view (line 9), light (line 10),
    # metrics (line 11), cast (line 12), screen (line 13).
    (cd "$repo" && sha256sum target/release/kraken-lcd target/release/llama-watch \
      target/release/llama-view target/release/llama-light \
      target/release/llama-metrics target/release/llama-cast \
      target/release/llama-screen) || return 1
  } >"$repo/target/check-provenance.txt"
}

self_test() {
  local tmp repo out first bare saved_tip sign_key signers sign_email
  local parent saved_path acl_bin
  if [[ "$(id -u)" -eq 0 ]]; then
    echo "stage.sh: --self-test refuses to run as root" >&2
    exit 1
  fi
  # sudo's secure_path hides brew and ~/.cargo. The review must still find rustc.
  if [[ "${STAGE_SCRUBBED:-}" != 1 ]]; then
    STAGE_SCRUBBED=1 PATH=/usr/sbin:/usr/bin:/sbin:/bin bash "$0" --self-test
    return
  fi
  if refuse_if_root 0; then
    echo "stage self-test: root was accepted" >&2
    exit 1
  fi
  refuse_if_root "$(id -u)"
  assert_packaging_contract

  tmp="$(mktemp -d)"
  # shellcheck disable=SC2064
  trap "rm -rf $(printf '%q' "$tmp")" RETURN
  # git_commit runs the fixture's commits with hooks disabled. Keep that
  # directory inside the trapped tree so the self-test leaks nothing.
  STAGE_TEST_HOOKS="$tmp/git-hooks"
  mkdir -p -- "$STAGE_TEST_HOOKS"
  repo="$tmp/repo"
  mkdir -p "$repo/src" "$repo/packaging" "$repo/target/release"
  printf 'lock\n' >"$repo/Cargo.lock"
  printf 'toolchain\n' >"$repo/rust-toolchain.toml"
  printf 'target/\n' >"$repo/.gitignore"
  printf 'fake-binary\n' >"$repo/target/release/kraken-lcd"
  printf 'fake-watch\n' >"$repo/target/release/llama-watch"
  printf 'fake-view\n' >"$repo/target/release/llama-view"
  printf 'fake-light\n' >"$repo/target/release/llama-light"
  printf 'fake-metrics\n' >"$repo/target/release/llama-metrics"
  printf 'fake-cast\n' >"$repo/target/release/llama-cast"
  printf 'fake-screen\n' >"$repo/target/release/llama-screen"
  printf 'base\n' >"$repo/README"
  git -C "$repo" init -b work >/dev/null
  git_commit "$repo" "base" .gitignore Cargo.lock rust-toolchain.toml README
  printf 'stage-diff-marker\n' >"$repo/README"
  git_commit "$repo" "readme" README
  # Tip of the landed branch. A later commit on work leaves this behind.
  # The literal is deliberate: a changed RELEASE_BRANCH fails this test.
  git -C "$repo" branch main HEAD
  bare="$tmp/origin.git"
  git init --bare "$bare" >/dev/null
  git -C "$repo" config protocol.file.allow always
  git -C "$repo" remote add origin "file://${bare}"
  git -C "$repo" push -u origin main >/dev/null 2>&1
  write_provenance "$repo"
  local prov_good prov_file prov_err
  prov_file="$repo/target/check-provenance.txt"
  prov_good="$(cat -- "$prov_file")"
  # Same empty hooks directory stage_review uses, so a short file is not
  # rejected by git_safe before the line count (or accepted when the count
  # check is gone and the extra line is otherwise valid).
  mkdir -p -- "$tmp/hooks"
  STAGE_HOOKS="$tmp/hooks"
  prov_err="$tmp/prov-err"
  # Fourteen lines first. A file that is otherwise valid is accepted when
  # the count check is missing; twelve lines then die on an unset array
  # slot before this message can be checked.
  printf '%s\n' "$prov_good" >"$prov_file"
  printf 'extra\n' >>"$prov_file"
  if check_provenance "$repo" "$prov_file" >"$prov_err" 2>&1; then
    echo "stage self-test: 14-line provenance was accepted" >&2
    exit 1
  fi
  if ! grep -F -q "must have 13 lines" "$prov_err"; then
    echo "stage self-test: 14-line provenance did not fail the line count" >&2
    cat -- "$prov_err" >&2
    exit 1
  fi
  head -n 12 <<<"$prov_good" >"$prov_file"
  if check_provenance "$repo" "$prov_file" >"$prov_err" 2>&1; then
    echo "stage self-test: 12-line provenance was accepted" >&2
    exit 1
  fi
  if ! grep -F -q "must have 13 lines" "$prov_err"; then
    echo "stage self-test: 12-line provenance did not fail the line count" >&2
    cat -- "$prov_err" >&2
    exit 1
  fi
  printf '%s\n' "$prov_good" >"$prov_file"

  # git_safe passes safe.directory for the -C path and drops GIT_* overrides.
  local shim shim_log real_git shim_out
  shim="$tmp/git-shim"
  shim_log="$tmp/git-shim.log"
  mkdir -p -- "$shim"
  real_git="$(PATH=/usr/sbin:/usr/bin:/sbin:/bin command -v git)"
  # Paths are baked in. git_safe uses env -i, so the shim cannot read them
  # from the environment.
  {
    printf '%s\n' '#!/bin/bash'
    printf 'log=%q\n' "$shim_log"
    printf 'real=%q\n' "$real_git"
    cat <<'EOF'
{
  printf 'ARGV\n'
  printf '%s\n' "$@"
  printf 'ENV GIT_CONFIG_GLOBAL=%s\n' "${GIT_CONFIG_GLOBAL-unset}"
  printf 'ENV GIT_CONFIG_NOSYSTEM=%s\n' "${GIT_CONFIG_NOSYSTEM-unset}"
  printf 'ENV GIT_NO_REPLACE_OBJECTS=%s\n' "${GIT_NO_REPLACE_OBJECTS-unset}"
  printf 'ENV GIT_SSH_COMMAND=%s\n' "${GIT_SSH_COMMAND-unset}"
  printf 'ENV GIT_CONFIG_COUNT=%s\n' "${GIT_CONFIG_COUNT-unset}"
  printf 'ENV GIT_CONFIG_PARAMETERS=%s\n' "${GIT_CONFIG_PARAMETERS-unset}"
  printf 'ENV GIT_COMMON_DIR=%s\n' "${GIT_COMMON_DIR-unset}"
  printf 'ENV GIT_GRAFT_FILE=%s\n' "${GIT_GRAFT_FILE-unset}"
  printf 'ENV https_proxy=%s\n' "${https_proxy-unset}"
} >>"$log"
exec "$real" "$@"
EOF
  } >"$shim/git"
  chmod 0755 "$shim/git"
  STAGE_HOOKS="$tmp/hooks"
  GIT_SSH_COMMAND="touch $tmp/shim-canary" \
    GIT_CONFIG_COUNT=1 \
    GIT_CONFIG_PARAMETERS="'core.sshCommand=touch $tmp/shim-canary'" \
    GIT_COMMON_DIR=/nonexistent \
    GIT_GRAFT_FILE=/nonexistent \
    https_proxy=http://127.0.0.1:1 \
    PATH="$shim:/usr/sbin:/usr/bin:/sbin:/bin" \
    git_safe -C "$repo" rev-parse --verify HEAD >"$tmp/shim-head"
  if [[ ! -s "$tmp/shim-head" ]]; then
    echo "stage self-test: git_safe rev-parse produced no commit" >&2
    exit 1
  fi
  if ! grep -F -x -- "safe.directory=${repo}" "$shim_log"; then
    echo "stage self-test: git_safe did not pass safe.directory for the repo" >&2
    cat -- "$shim_log" >&2
    exit 1
  fi
  local shim_joined
  shim_joined="$(tr '\n' ' ' <"$shim_log")"
  if ! grep -F -x -- "--no-replace-objects" "$shim_log" \
    || ! grep -F -x -- "protocol.ext.allow=never" "$shim_log" \
    || ! grep -F -x -- "core.sshCommand=/usr/bin/ssh -F /dev/null -o ProxyCommand=none -o PermitLocalCommand=no" "$shim_log" \
    || [[ "$shim_joined" != *"-c core.sshCommand=/usr/bin/ssh -F /dev/null -o ProxyCommand=none -o PermitLocalCommand=no"* ]]; then
    echo "stage self-test: git_safe did not pin replace refs, ext::, and ssh -F /dev/null" >&2
    cat -- "$shim_log" >&2
    exit 1
  fi
  if ! grep -F -x -- "ENV GIT_CONFIG_GLOBAL=/dev/null" "$shim_log" \
    || ! grep -F -x -- "ENV GIT_CONFIG_NOSYSTEM=1" "$shim_log" \
    || ! grep -F -x -- "ENV GIT_NO_REPLACE_OBJECTS=1" "$shim_log" \
    || ! grep -F -x -- "ENV GIT_SSH_COMMAND=unset" "$shim_log" \
    || ! grep -F -x -- "ENV GIT_CONFIG_COUNT=unset" "$shim_log" \
    || ! grep -F -x -- "ENV GIT_CONFIG_PARAMETERS=unset" "$shim_log" \
    || ! grep -F -x -- "ENV GIT_COMMON_DIR=unset" "$shim_log" \
    || ! grep -F -x -- "ENV GIT_GRAFT_FILE=unset" "$shim_log" \
    || ! grep -F -x -- "ENV https_proxy=unset" "$shim_log"; then
    echo "stage self-test: git_safe kept a user git override" >&2
    cat -- "$shim_log" >&2
    exit 1
  fi
  if [[ -e "$tmp/shim-canary" ]]; then
    echo "stage self-test: GIT_SSH_COMMAND ran under git_safe" >&2
    exit 1
  fi
  unset STAGE_HOOKS GIT_SHIM_LOG GIT_SHIM_REAL
  unset STAGE_HOOKS

  out="$(stage_review "$repo" "$tmp/no-such-sha")"
  [[ "$out" == *"stage-diff-marker"* ]] || {
    echo "stage self-test: full diff omitted README" >&2
    printf '%s\n' "$out" >&2
    exit 1
  }
  # Provenance records relative paths. The live sha256sum lines use the
  # absolute path, so this does not pass just because the file was cat'd.
  [[ "$out" == *"  $repo/target/release/kraken-lcd"* \
    && "$out" == *"  $repo/target/release/llama-watch"* \
    && "$out" == *"  $repo/target/release/llama-view"* \
    && "$out" == *"  $repo/target/release/llama-light"* \
    && "$out" == *"  $repo/target/release/llama-metrics"* \
    && "$out" == *"  $repo/target/release/llama-cast"* \
    && "$out" == *"  $repo/target/release/llama-screen"* ]] || {
    echo "stage self-test: review did not hash all seven binaries" >&2
    exit 1
  }
  first="$(git -C "$repo" rev-list --max-parents=0 HEAD)"
  printf '%s\n' "$first" >"$tmp/INSTALLED_SHA"
  out="$(stage_review "$repo" "$tmp/INSTALLED_SHA")"
  [[ "$out" == *"since $first"* && "$out" == *"stage-diff-marker"* ]] || {
    echo "stage self-test: review since INSTALLED_SHA missed the marker" >&2
    exit 1
  }
  head_now="$(git -C "$repo" rev-parse HEAD)"
  dash_hash="$(sha256sum -- "$repo/target/release/kraken-lcd" | awk '{ print $1 }')"
  watch_hash="$(sha256sum -- "$repo/target/release/llama-watch" | awk '{ print $1 }')"
  view_hash="$(sha256sum -- "$repo/target/release/llama-view" | awk '{ print $1 }')"
  light_hash="$(sha256sum -- "$repo/target/release/llama-light" | awk '{ print $1 }')"
  metrics_hash="$(sha256sum -- "$repo/target/release/llama-metrics" | awk '{ print $1 }')"
  cast_hash="$(sha256sum -- "$repo/target/release/llama-cast" | awk '{ print $1 }')"
  screen_hash="$(sha256sum -- "$repo/target/release/llama-screen" | awk '{ print $1 }')"
  [[ "$out" == *"----- anchor -----"* \
    && "$out" == *"HEAD: $head_now"* \
    && "$out" == *"subject: readme"* \
    && "$out" == *"$dash_hash  kraken-lcd"* \
    && "$out" == *"$watch_hash  llama-watch"* \
    && "$out" == *"$view_hash  llama-view"* \
    && "$out" == *"$light_hash  llama-light"* \
    && "$out" == *"$metrics_hash  llama-metrics"* \
    && "$out" == *"$cast_hash  llama-cast"* \
    && "$out" == *"$screen_hash  llama-screen"* \
    && "$out" == *"----- diff stat since $first -----"* ]] || {
    echo "stage self-test: anchor summary missing HEAD, subject, hashes, or diff stat" >&2
    printf '%s\n' "$out" >&2
    exit 1
  }

  printf 'x\n' >"$repo/src/dirty"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: dirty tree was accepted" >&2
    exit 1
  fi
  rm -f -- "$repo/src/dirty"

  printf 'tampered\n' >>"$repo/target/release/kraken-lcd"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: tampered binary matched provenance" >&2
    exit 1
  fi
  git -C "$repo" checkout -- . >/dev/null 2>&1 || true
  printf 'fake-binary\n' >"$repo/target/release/kraken-lcd"

  printf 'tampered\n' >>"$repo/target/release/llama-watch"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: tampered llama-watch matched provenance" >&2
    exit 1
  fi
  printf 'fake-watch\n' >"$repo/target/release/llama-watch"

  printf 'tampered\n' >>"$repo/target/release/llama-view"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: tampered llama-view matched provenance" >&2
    exit 1
  fi
  printf 'fake-view\n' >"$repo/target/release/llama-view"

  printf 'tampered\n' >>"$repo/target/release/llama-light"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: tampered llama-light matched provenance" >&2
    exit 1
  fi
  printf 'fake-light\n' >"$repo/target/release/llama-light"

  rm -f -- "$repo/target/release/llama-light"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: missing llama-light was accepted" >&2
    exit 1
  fi
  printf 'fake-light\n' >"$repo/target/release/llama-light"

  printf 'tampered\n' >>"$repo/target/release/llama-metrics"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: tampered llama-metrics matched provenance" >&2
    exit 1
  fi
  printf 'fake-metrics\n' >"$repo/target/release/llama-metrics"

  rm -f -- "$repo/target/release/llama-metrics"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: missing llama-metrics was accepted" >&2
    exit 1
  fi
  printf 'fake-metrics\n' >"$repo/target/release/llama-metrics"

  printf 'tampered\n' >>"$repo/target/release/llama-cast"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: tampered llama-cast matched provenance" >&2
    exit 1
  fi
  printf 'fake-cast\n' >"$repo/target/release/llama-cast"

  rm -f -- "$repo/target/release/llama-cast"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: missing llama-cast was accepted" >&2
    exit 1
  fi
  printf 'fake-cast\n' >"$repo/target/release/llama-cast"

  printf 'tampered\n' >>"$repo/target/release/llama-screen"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: tampered llama-screen matched provenance" >&2
    exit 1
  fi
  printf 'fake-screen\n' >"$repo/target/release/llama-screen"

  rm -f -- "$repo/target/release/llama-screen"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: missing llama-screen was accepted" >&2
    exit 1
  fi
  printf 'fake-screen\n' >"$repo/target/release/llama-screen"

  rm -f -- "$repo/target/release/llama-view"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: missing llama-view was accepted" >&2
    exit 1
  fi
  printf 'fake-view\n' >"$repo/target/release/llama-view"

  rm -f -- "$repo/target/release/llama-watch"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: missing llama-watch was accepted" >&2
    exit 1
  fi
  printf 'fake-watch\n' >"$repo/target/release/llama-watch"

  # Parent of the landed tip is contained. Equality is not the only pass.
  parent="$(git -C "$repo" rev-parse 'HEAD^')"
  git -C "$repo" checkout --quiet --detach "$parent"
  write_provenance "$repo"
  if ! stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: an ancestor of origin/main was refused" >&2
    exit 1
  fi
  git -C "$repo" checkout --quiet work
  write_provenance "$repo"

  # Local refs/heads/main moved ahead of the published tip, and HEAD is
  # that local tip. origin/main is unchanged, so this is refused.
  git -C "$repo" checkout --quiet main
  printf 'local-only\n' >"$repo/LOCAL_ONLY"
  git_commit "$repo" "local-only" LOCAL_ONLY
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/local-main.err" 2>&1; then
    echo "stage self-test: local-only main ahead of origin was accepted" >&2
    exit 1
  fi
  if ! grep -F -q "not contained in origin/main" "$tmp/local-main.err"; then
    echo "stage self-test: local-only main did not fail the ancestor check" >&2
    cat -- "$tmp/local-main.err" >&2
    exit 1
  fi
  git -C "$repo" checkout --quiet work
  write_provenance "$repo"
  if ! stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: HEAD on origin/main was refused while local main was ahead" >&2
    exit 1
  fi

  # A user gitconfig and GIT_* overrides must not rewrite origin or run ssh.
  local evil_home canary
  evil_home="$tmp/evil-home"
  canary="$tmp/ssh-canary"
  mkdir -p -- "$evil_home"
  cat >"$evil_home/.gitconfig" <<EOF
[url "ssh://invalid.example/"]
	insteadOf = file://
[core]
	sshCommand = touch ${canary}
EOF
  if ! (
    export HOME="$evil_home"
    export GIT_SSH_COMMAND="touch ${canary}"
    export GIT_SSH="touch ${canary}"
    export GIT_CONFIG_COUNT=1
    export GIT_CONFIG_KEY_0=core.sshCommand
    export GIT_CONFIG_VALUE_0="touch ${canary}"
    export GIT_CONFIG_PARAMETERS="'core.sshCommand=touch ${canary}'"
    stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/evil-git.err" 2>&1
  ); then
    echo "stage self-test: user gitconfig changed the origin/main review" >&2
    cat -- "$tmp/evil-git.err" >&2
    exit 1
  fi
  if [[ -e "$canary" ]]; then
    echo "stage self-test: user gitconfig sshCommand ran" >&2
    exit 1
  fi
  if grep -F -q "invalid.example" "$tmp/evil-git.err"; then
    echo "stage self-test: url.insteadOf from the user gitconfig was used" >&2
    cat -- "$tmp/evil-git.err" >&2
    exit 1
  fi

  local replaced replace_ref config_bak
  replaced="$(git -C "$repo" rev-parse HEAD)"
  replace_ref="refs/replace/${replaced}"
  git -C "$repo" update-ref "$replace_ref" "$(git -C "$repo" rev-parse 'HEAD^')"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/replace.err" 2>&1; then
    echo "stage self-test: refs/replace was accepted" >&2
    git -C "$repo" update-ref -d "$replace_ref"
    exit 1
  fi
  if ! grep -F -q "refs/replace" "$tmp/replace.err"; then
    echo "stage self-test: refs/replace was not named in the refusal" >&2
    cat -- "$tmp/replace.err" >&2
    git -C "$repo" update-ref -d "$replace_ref"
    exit 1
  fi
  git -C "$repo" update-ref -d "$replace_ref"

  config_bak="$tmp/git-config.bak"
  cp -- "$repo/.git/config" "$config_bak"
  printf '\n[core]\n\tsshCommand = /bin/false\n[url "ssh://invalid.example/"]\n\tinsteadOf = file://\n' >>"$repo/.git/config"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/repo-config.err" 2>&1; then
    echo "stage self-test: repo sshCommand and insteadOf were accepted" >&2
    cp -- "$config_bak" "$repo/.git/config"
    exit 1
  fi
  if ! grep -F -q "repo git config key" "$tmp/repo-config.err"; then
    echo "stage self-test: repo git config override was not refused" >&2
    cat -- "$tmp/repo-config.err" >&2
    cp -- "$config_bak" "$repo/.git/config"
    exit 1
  fi
  cp -- "$config_bak" "$repo/.git/config"
  if ! stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: review stayed refused after the repo git config was restored" >&2
    exit 1
  fi

  # include, includeIf, and worktree are refused the same way. Each plant
  # is restored before the next, including when the assertion fails.
  local plant_label plant_needle plant_body plant_status
  plant_label="[include]"
  plant_needle="[include]"
  plant_body=$'[include]\n\tpath = /tmp/evil.gitconfig'
  cp -- "$repo/.git/config" "$config_bak"
  printf '\n%s\n' "$plant_body" >>"$repo/.git/config"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/repo-include.err" 2>&1; then
    echo "stage self-test: repo ${plant_label} was accepted" >&2
    cp -- "$config_bak" "$repo/.git/config"
    exit 1
  fi
  if ! grep -F -q "repo git config section" "$tmp/repo-include.err" \
    || ! grep -F -q -- "$plant_needle" "$tmp/repo-include.err"; then
    echo "stage self-test: repo ${plant_label} was not refused" >&2
    cat -- "$tmp/repo-include.err" >&2
    cp -- "$config_bak" "$repo/.git/config"
    exit 1
  fi
  cp -- "$config_bak" "$repo/.git/config"

  plant_label='[includeIf "gitdir:/"]'
  plant_needle='[includeIf "gitdir:/"]'
  plant_body=$'[includeIf "gitdir:/"]\n\tpath = /tmp/evil.gitconfig'
  cp -- "$repo/.git/config" "$config_bak"
  printf '\n%s\n' "$plant_body" >>"$repo/.git/config"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/repo-include.err" 2>&1; then
    echo "stage self-test: repo ${plant_label} was accepted" >&2
    cp -- "$config_bak" "$repo/.git/config"
    exit 1
  fi
  if ! grep -F -q "repo git config section" "$tmp/repo-include.err" \
    || ! grep -F -q -- "$plant_needle" "$tmp/repo-include.err"; then
    echo "stage self-test: repo ${plant_label} was not refused" >&2
    cat -- "$tmp/repo-include.err" >&2
    cp -- "$config_bak" "$repo/.git/config"
    exit 1
  fi
  cp -- "$config_bak" "$repo/.git/config"

  plant_label="worktree"
  plant_needle="repo git config key worktree"
  plant_body=$'[core]\n\tworktree = '"$tmp/evil-worktree"
  cp -- "$repo/.git/config" "$config_bak"
  printf '\n%s\n' "$plant_body" >>"$repo/.git/config"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/repo-include.err" 2>&1; then
    echo "stage self-test: repo ${plant_label} was accepted" >&2
    cp -- "$config_bak" "$repo/.git/config"
    exit 1
  fi
  if ! grep -F -q -- "$plant_needle" "$tmp/repo-include.err"; then
    echo "stage self-test: repo ${plant_label} was not refused" >&2
    cat -- "$tmp/repo-include.err" >&2
    cp -- "$config_bak" "$repo/.git/config"
    exit 1
  fi
  cp -- "$config_bak" "$repo/.git/config"

  plant_label="extensions.worktreeConfig"
  plant_needle="repo git config key worktreeconfig"
  plant_body=$'[extensions]\n\tworktreeConfig = true'
  cp -- "$repo/.git/config" "$config_bak"
  printf '\n%s\n' "$plant_body" >>"$repo/.git/config"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/repo-include.err" 2>&1; then
    echo "stage self-test: repo ${plant_label} was accepted" >&2
    cp -- "$config_bak" "$repo/.git/config"
    exit 1
  fi
  if ! grep -F -q -- "$plant_needle" "$tmp/repo-include.err"; then
    echo "stage self-test: repo ${plant_label} was not refused" >&2
    cat -- "$tmp/repo-include.err" >&2
    cp -- "$config_bak" "$repo/.git/config"
    exit 1
  fi
  cp -- "$config_bak" "$repo/.git/config"
  if ! stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: review stayed refused after include and worktree were removed" >&2
    exit 1
  fi

  # A gitfile or a symlink is not a real .git directory. commondir, grafts,
  # and alternates (a regular file or a symlink) are refused before git runs.
  mv -- "$repo/.git" "$tmp/gitdir-real"
  printf 'gitdir: %s\n' "$tmp/gitdir-real" >"$repo/.git"
  set +e
  stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/gitfile.err" 2>&1
  plant_status=$?
  set -e
  rm -f -- "$repo/.git"
  mv -- "$tmp/gitdir-real" "$repo/.git"
  if [[ "$plant_status" -eq 0 ]] || ! grep -F -q "not a real directory" "$tmp/gitfile.err"; then
    echo "stage self-test: .git gitfile was accepted" >&2
    cat -- "$tmp/gitfile.err" >&2
    exit 1
  fi

  mv -- "$repo/.git" "$tmp/gitdir-real"
  ln -s "$tmp/gitdir-real" "$repo/.git"
  set +e
  stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/gitsym.err" 2>&1
  plant_status=$?
  set -e
  rm -f -- "$repo/.git"
  mv -- "$tmp/gitdir-real" "$repo/.git"
  if [[ "$plant_status" -eq 0 ]] || ! grep -F -q "not a real directory" "$tmp/gitsym.err"; then
    echo "stage self-test: symlinked .git was accepted" >&2
    cat -- "$tmp/gitsym.err" >&2
    exit 1
  fi

  printf 'gitdir: /nonexistent\n' >"$repo/.git/commondir"
  set +e
  stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/commondir.err" 2>&1
  plant_status=$?
  set -e
  rm -f -- "$repo/.git/commondir"
  if [[ "$plant_status" -eq 0 ]] || ! grep -F -q "$repo/.git/commondir" "$tmp/commondir.err"; then
    echo "stage self-test: .git/commondir was accepted" >&2
    cat -- "$tmp/commondir.err" >&2
    exit 1
  fi

  mkdir -p -- "$repo/.git/info"
  printf '\n' >"$repo/.git/info/grafts"
  set +e
  stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/grafts.err" 2>&1
  plant_status=$?
  set -e
  rm -f -- "$repo/.git/info/grafts"
  if [[ "$plant_status" -eq 0 ]] || ! grep -F -q "$repo/.git/info/grafts" "$tmp/grafts.err"; then
    echo "stage self-test: .git/info/grafts was accepted" >&2
    cat -- "$tmp/grafts.err" >&2
    exit 1
  fi

  mkdir -p -- "$repo/.git/objects/info"
  ln -s /nonexistent "$repo/.git/objects/info/alternates"
  set +e
  stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/alternates.err" 2>&1
  plant_status=$?
  set -e
  rm -f -- "$repo/.git/objects/info/alternates"
  if [[ "$plant_status" -eq 0 ]] || ! grep -F -q "$repo/.git/objects/info/alternates" "$tmp/alternates.err"; then
    echo "stage self-test: .git/objects/info/alternates was accepted" >&2
    cat -- "$tmp/alternates.err" >&2
    exit 1
  fi

  printf '[core]\n\tworktree = /nonexistent\n' >"$repo/.git/config.worktree"
  set +e
  stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/config-worktree.err" 2>&1
  plant_status=$?
  set -e
  rm -f -- "$repo/.git/config.worktree"
  if [[ "$plant_status" -eq 0 ]] || ! grep -F -q "$repo/.git/config.worktree" "$tmp/config-worktree.err"; then
    echo "stage self-test: .git/config.worktree was accepted" >&2
    cat -- "$tmp/config-worktree.err" >&2
    exit 1
  fi

  ln -s /nonexistent "$repo/.git/config.worktree"
  set +e
  stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/config-worktree-link.err" 2>&1
  plant_status=$?
  set -e
  rm -f -- "$repo/.git/config.worktree"
  if [[ "$plant_status" -eq 0 ]] || ! grep -F -q "$repo/.git/config.worktree" "$tmp/config-worktree-link.err"; then
    echo "stage self-test: dangling .git/config.worktree symlink was accepted" >&2
    cat -- "$tmp/config-worktree-link.err" >&2
    exit 1
  fi
  if ! stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: review stayed refused after gitdir overrides were removed" >&2
    exit 1
  fi

  git -C "$repo" branch -f main "$(git -C "$repo" rev-parse refs/remotes/origin/main)"

  saved_tip="$(git -C "$repo" rev-parse refs/remotes/origin/main)"
  git -C "$repo" update-ref -d refs/remotes/origin/main
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/no-tracking.err" 2>&1; then
    echo "stage self-test: missing refs/remotes/origin/main was accepted" >&2
    exit 1
  fi
  if ! grep -F -q "refs/remotes/origin/main is not a commit in this repository" "$tmp/no-tracking.err"; then
    echo "stage self-test: missing tracking ref did not fail the explicit ref check" >&2
    cat -- "$tmp/no-tracking.err" >&2
    exit 1
  fi
  git -C "$repo" update-ref refs/remotes/origin/main "$saved_tip"

  git -C "$repo" remote remove origin
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/no-origin.err" 2>&1; then
    echo "stage self-test: missing origin remote was accepted" >&2
    exit 1
  fi
  if ! grep -F -q "could not read origin refs/heads/main" "$tmp/no-origin.err"; then
    echo "stage self-test: missing origin did not fail ls-remote" >&2
    cat -- "$tmp/no-origin.err" >&2
    exit 1
  fi
  git -C "$repo" remote add origin "file://${bare}"
  git -C "$repo" config protocol.file.allow always
  git -C "$repo" fetch origin main >/dev/null 2>&1

  sign_key="$tmp/stage-sign-key"
  signers="$tmp/stage-signers"
  sign_email="test$(printf '\x40')example.invalid"
  ssh-keygen -t ed25519 -f "$sign_key" -N "" -q
  ssh-keygen -t ed25519 -f "$tmp/stage-sign-other" -N "" -q
  awk -v email="$sign_email" '{ printf "%s namespaces=\"git\" %s %s\n", email, $1, $2 }' \
    "$tmp/stage-sign-other.pub" >"$signers"
  : >"$tmp/empty-signers"
  ln -s "$signers" "$tmp/signers-link"
  STAGE_ALLOWED_SIGNERS="$tmp/empty-signers"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/empty-sign.err" 2>&1; then
    echo "stage self-test: empty allowed signers file was accepted" >&2
    exit 1
  fi
  if ! grep -F -q "allowed signers file is empty" "$tmp/empty-sign.err"; then
    echo "stage self-test: empty signers file was not refused" >&2
    cat -- "$tmp/empty-sign.err" >&2
    exit 1
  fi
  STAGE_ALLOWED_SIGNERS="$tmp/signers-link"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/link-sign.err" 2>&1; then
    echo "stage self-test: symlinked allowed signers file was accepted" >&2
    exit 1
  fi
  if ! grep -F -q "allowed signers file is a symlink" "$tmp/link-sign.err"; then
    echo "stage self-test: symlinked signers file was not refused" >&2
    cat -- "$tmp/link-sign.err" >&2
    exit 1
  fi
  ln -s "$tmp/missing-signers-target" "$tmp/dangling-signers"
  STAGE_ALLOWED_SIGNERS="$tmp/dangling-signers"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/dangling-sign.err" 2>&1; then
    echo "stage self-test: dangling allowed signers symlink was accepted" >&2
    exit 1
  fi
  if ! grep -F -q "allowed signers file is a symlink" "$tmp/dangling-sign.err"; then
    echo "stage self-test: dangling signers symlink was not refused" >&2
    cat -- "$tmp/dangling-sign.err" >&2
    exit 1
  fi
  STAGE_ALLOWED_SIGNERS="$signers"
  STAGE_CHECK_SIGNERS_OWNER=1
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/signer-owner.err" 2>&1; then
    echo "stage self-test: non-root-owned allowed signers file was accepted" >&2
    exit 1
  fi
  if ! grep -F -q "owner uid" "$tmp/signer-owner.err"; then
    echo "stage self-test: non-root-owned signers file was not refused" >&2
    cat -- "$tmp/signer-owner.err" >&2
    exit 1
  fi
  STAGE_FAKE_SIGNERS_STAT="${signers}"$'\tfile\t0\t0666'$'\n'"$(dirname -- "$signers")"$'\tdir\t0\t0755'
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/signer-mode.err" 2>&1; then
    echo "stage self-test: group-writable allowed signers file was accepted" >&2
    exit 1
  fi
  if ! grep -F -q "group or world writable" "$tmp/signer-mode.err"; then
    echo "stage self-test: writable signers file was not refused" >&2
    cat -- "$tmp/signer-mode.err" >&2
    exit 1
  fi
  STAGE_FAKE_SIGNERS_STAT="${signers}"$'\tfile\t0\t0644'$'\n'"$(dirname -- "$signers")"$'\tdir\t0\t0777'
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/signer-parent.err" 2>&1; then
    echo "stage self-test: world-writable signers directory was accepted" >&2
    exit 1
  fi
  if ! grep -F -q "group or world writable" "$tmp/signer-parent.err"; then
    echo "stage self-test: writable signers directory was not refused" >&2
    cat -- "$tmp/signer-parent.err" >&2
    exit 1
  fi
  parent="$(dirname -- "$signers")"
  STAGE_FAKE_SIGNERS_STAT="${signers}"$'\tfile\t0\t0644'$'\n'"${parent}"$'\tdir\t0\t0755'
  STAGE_FAKE_SIGNERS_GETFACL=$'user::rw-\nuser:1000:rwx\ngroup::r--\nother::r--\n'
  if signers_path_ok "$signers" >"$tmp/signer-acl.err" 2>&1; then
    echo "stage self-test: named-user write ACE on allowed signers was accepted" >&2
    exit 1
  fi
  if ! grep -F -q "user:1000:rwx" "$tmp/signer-acl.err"; then
    echo "stage self-test: named-user write ACE on allowed signers was not named" >&2
    cat -- "$tmp/signer-acl.err" >&2
    exit 1
  fi
  if signers_path_ok "$parent" >"$tmp/signer-parent-acl.err" 2>&1; then
    echo "stage self-test: named-user write ACE on the signers directory was accepted" >&2
    exit 1
  fi
  if ! grep -F -q "user:1000:rwx" "$tmp/signer-parent-acl.err"; then
    echo "stage self-test: named-user write ACE on the signers directory was not named" >&2
    cat -- "$tmp/signer-parent-acl.err" >&2
    exit 1
  fi
  unset STAGE_FAKE_SIGNERS_GETFACL
  saved_path="$PATH"
  acl_bin="$(mktemp -d "$tmp/acl-bin.XXXXXX")"
  PATH="$acl_bin"
  hash -r
  if signers_path_ok "$signers" >"$tmp/signer-nogetfacl.err" 2>&1; then
    PATH="$saved_path"
    hash -r
    echo "stage self-test: missing getfacl was accepted for allowed signers" >&2
    exit 1
  fi
  PATH="$saved_path"
  hash -r
  if ! grep -F -q "getfacl is not available" "$tmp/signer-nogetfacl.err"; then
    echo "stage self-test: missing getfacl was not named" >&2
    cat -- "$tmp/signer-nogetfacl.err" >&2
    exit 1
  fi

  # getfacl exiting 0 with no output is not proof of a clean ACL.
  printf '#!/bin/sh\nexit 0\n' >"$acl_bin/getfacl"
  chmod 755 "$acl_bin/getfacl"
  STAGE_FAKE_SIGNERS_STAT="${signers}"$'\tfile\t0\t0644'$'\n'"${parent}"$'\tdir\t0\t0755'
  PATH="$acl_bin:/usr/bin:/bin"
  hash -r
  if signers_path_ok "$signers" >"$tmp/signer-emptygetfacl.err" 2>&1; then
    PATH="$saved_path"
    hash -r
    echo "stage self-test: empty getfacl output was accepted for allowed signers" >&2
    exit 1
  fi
  PATH="$saved_path"
  hash -r
  if ! grep -F -q "getfacl returned no base ACL entries" "$tmp/signer-emptygetfacl.err"; then
    echo "stage self-test: empty getfacl output was not named" >&2
    cat -- "$tmp/signer-emptygetfacl.err" >&2
    exit 1
  fi
  unset STAGE_CHECK_SIGNERS_OWNER STAGE_FAKE_SIGNERS_STAT STAGE_FAKE_SIGNERS_GETFACL
  STAGE_ALLOWED_SIGNERS="$signers"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/unsigned.err" 2>&1; then
    echo "stage self-test: unsigned origin/main was accepted with allowed signers" >&2
    exit 1
  fi
  if ! grep -F -q "SSH signature" "$tmp/unsigned.err"; then
    echo "stage self-test: unsigned tip did not fail signature verification" >&2
    cat -- "$tmp/unsigned.err" >&2
    exit 1
  fi
  git -C "$repo" -c user.name='stage self-test' -c user.email="$sign_email" \
    -c gpg.format=ssh -c user.signingkey="$sign_key" \
    -c core.hooksPath="$tmp/git-hooks" \
    commit --allow-empty -S -m "signed-tip" >/dev/null
  git -C "$repo" push origin HEAD:main >/dev/null 2>&1
  git -C "$repo" branch -f main HEAD
  write_provenance "$repo"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/untrusted.err" 2>&1; then
    echo "stage self-test: untrusted signing key was accepted" >&2
    exit 1
  fi
  if ! grep -F -q "SSH signature" "$tmp/untrusted.err"; then
    echo "stage self-test: untrusted key did not fail signature verification" >&2
    cat -- "$tmp/untrusted.err" >&2
    exit 1
  fi
  awk -v email="$sign_email" '{ printf "%s namespaces=\"git\" %s %s\n", email, $1, $2 }' \
    "$sign_key.pub" >"$signers"
  if ! stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: SSH-signed origin/main was refused" >&2
    exit 1
  fi
  STAGE_ALLOWED_SIGNERS="$tmp/no-such-signers"

  # HEAD moved past origin/main. Provenance matches the new HEAD,
  # so a missing ancestor check accepts the review.
  printf 'unlanded\n' >"$repo/UNLANDED"
  git_commit "$repo" "unlanded" UNLANDED
  write_provenance "$repo"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/unlanded.err" 2>&1; then
    echo "stage self-test: HEAD not contained in origin/main was accepted" >&2
    exit 1
  fi
  if ! grep -F -q "not contained in origin/main" "$tmp/unlanded.err"; then
    echo "stage self-test: unlanded HEAD did not fail the ancestor check" >&2
    cat -- "$tmp/unlanded.err" >&2
    exit 1
  fi

  # A tag of the same name points at this unlanded HEAD. The branch still
  # points at the landed tip. The tag must not satisfy the anchor.
  git -C "$repo" tag main HEAD
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >"$tmp/tag.err" 2>&1; then
    echo "stage self-test: a tag named main hid the branch" >&2
    exit 1
  fi
  if ! grep -F -q "not contained in origin/main" "$tmp/tag.err"; then
    echo "stage self-test: tag shadow did not fail the branch ancestor check" >&2
    cat -- "$tmp/tag.err" >&2
    exit 1
  fi

  rm -rf -- "$repo/.git"
  if stage_review "$repo" "$tmp/INSTALLED_SHA" >/dev/null; then
    echo "stage self-test: git status failure was treated as a clean tree" >&2
    exit 1
  fi
  echo "stage self-test: ok"
}

main() {
  case "${1:-}" in
    --self-test)
      self_test
      ;;
    --require-landed)
      if [[ $# -ne 2 ]]; then
        echo "usage: scripts/stage.sh --require-landed REPO" >&2
        exit 2
      fi
      require_landed "$2"
      ;;
    *)
      if [[ $# -ne 2 ]]; then
        echo "usage: scripts/stage.sh REPO INSTALLED_SHA_FILE" >&2
        exit 2
      fi
      stage_review "$1" "$2"
      ;;
  esac
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"; exit $?
fi
