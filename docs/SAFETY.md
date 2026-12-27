# Safety

llama-bored writes to two devices that sit next to cooling. The NZXT Kraken
Z's USB device drives the LCD **and** the pump and fans of the CPU cooler;
kraken-lcd only wants the LCD. The ASUS Aura USB controller drives the
lighting on the fan headers; llama-light only wants the colours. This
document explains how both stay away from cooling, how the one networked
process (llama-metrics) is contained, what happens when something looks
wrong, and which risks remain.

## What "LCD-only" means

- **A closed command set.** The writer knows nine commands: LCD info, bucket
  query, bucket setup and delete, write start, end and pre-transfer, show a
  bucket, and show the stock screen. There is **no code, enum variant or
  constant** for pump or fan duty (`0x72`), init (`0x70`),
  brightness/orientation (`30 02`), built-in animations or firmware.
- **One way to build a report.** A HID report can only be built by the
  protocol encoder, which checks it against a const allowlist. The HID link
  accepts only that type, so there is no raw-bytes write path.
- **No device tricks.** The writer never detaches a kernel driver, changes the
  USB configuration, resets the device or sends control transfers. It claims
  only interface 0 (bulk frame data). The `nzxt-kraken3` hwmon driver stays
  bound and keeps reporting.
- **Never writes sysfs.** Cooling state is read from hwmon (read-only, and
  `/sys` is read-only inside the units). Nothing in the project writes
  `pwm*` or fan curves. The optional tty11 FANS panel reads `fanN_input`,
  `pwmN` and `pwmN_enable` of one motherboard hwmon, chosen by name, and fence
  S14 checks that its code has no way to write them.
- **No liquidctl at runtime**, and nothing calls `initialize`.
- **Checked on every build** by safety fences S1–S3 and S6–S20 (see
  [ARCHITECTURE.md](ARCHITECTURE.md#safety-fences)).

Cooling never depends on kraken-lcd. The cooler's firmware and the kernel
driver regulate the pump and fans whether it runs or not, so stopping or
crashing it changes nothing there.

## The cooling guard

Every device operation (upload, open-time checks, restore to stock, the
one-shot `show-image`, and the development-only `--query-buckets` and
`bench-upload` commands) is wrapped by a read-only guard. Like `show-image`,
the development commands refuse root and a claimed interface 0, and do
nothing while the latch below is present.

**Baseline**, taken just before the operation:

- the `z53` hwmon directory exists (found by name, not by number);
- `pwm1_enable` and `pwm2_enable` (the pump and fan **mode**);
- `fan1_input` (pump rpm) and `pwm1` (pump duty);
- the cooler's USB device number;
- no `1e71:3011` (bootloader) device present.

`pwm1`/`pwm2` **values** are logged but not compared on their own. The
firmware's own curve moves them all the time, and comparing them would cause
false halts. `pwm1` only steers the pump band below.

**Checks**, right after the operation (success or failure) and again about 2 s
later:

- `z53` still present;
- `pwm*_enable` identical;
- pump rpm explained by the pump duty. The firmware's curve moves `pwm1` in
  steps of at most 13 counts (one 5-point step of its whole-percent duty), and
  it can step up and back down between two reads. So the guard allows one
  step either side of the duties it saw: any duty from 13 below the lower of
  the baseline and check `pwm1` to 13 above the higher one, with the low end
  clamped at 1. This envelope is used only when both `pwm1` reads are present
  and non-zero and differ by at most 13. The pump passes when its rpm is
  within **max(15 % of that speed, 150 rpm)** of the baseline rpm times some
  duty in that range divided by the baseline duty, rounding half up (#147, #154, #156). The step size and band are
  constants, not config values. This applies on every check, so with the
  duty held at 64 and the pump at 953 rpm the lowest accepted speed is
  609 rpm. A stopped pump always halts. So does a speed no duty in that range
  explains. A `pwm1` read that is missing, zero, or more than 13 counts from
  the other read keeps the fixed band around the baseline rpm, and a speed
  outside that band halts;
- the same USB device number;
- still no bootloader device.

## The HALTED latch

Any failed check moves the writer to **HALTED**:

1. It logs at priority `crit` with both snapshots (`CRITICAL time=…
   reason=…`) and `cooling guard halted; collect only`. A start with the
   latch present logs `cooling guard latch is present; collect only`.
   `journalctl -u kraken-lcd -p crit` shows both.
2. It **stops all device I/O immediately**: no retries, and not even a "show
   stock" command.
3. It writes the latch file `/var/lib/kraken-lcd/halted` (fsynced, owned by
   `kraken-lcd`).
4. It keeps running and feeding the systemd watchdog, so systemd does not
   restart it into another attempt.

The latch **persists** across crashes, restarts and reboots (only a pump
latch can clear itself, as described below). While it exists,
`run` does no device I/O, and `restore-stock` (including the one in
`ExecStopPost`) exits without touching the device.

**A pump latch can clear itself (#158).** Every pump latch so far was a false
alarm from the firmware's own curve, so a latch with `reason=fan1_input` and a
valid `time=` clears itself after **10 minutes of continuous normal pump
operation**. While the latch can still clear itself, the service reads the same sysfs
values the guard reads once per loop (change mode: `writer.tick_s`, 0.5 s by
default and at most 2 s; stream mode: `stream_fps`) and opens no device
handle. A read is normal when it passes the guard's
checks against the read before it, the pump is not stopped, and `z53`, both
`pwm*_enable` modes and the USB device number match the latch's baseline with
no bootloader present. An abnormal read, a gap of more than 5 s between reads,
or a restart starts the 10 minutes over; the 10 minutes and the 5 s gap use the monotonic
clock, so a wall-clock change cannot shorten or reset them, and time spent
suspended does not count. Before removing the latch it records the
wall-clock time in `/var/lib/kraken-lcd/auto-cleared`; the latch is removed
only after that write succeeds, and a recorded clear counts even if the
removal then fails. At most **3 automatic clears** apply to each latch: every recorded clear
from 24 hours before that latch's `time=` onward counts, including later ones,
so the count does not shrink as time passes. If three already fall in it, the
latch stays until `clear-halt`, across restarts, and logs one `crit` line
saying so. Each automatic clear also logs
at `crit`. The writer then starts again through the normal open path,
with every check in place.

**Any other latch is a human decision.** A latch for any other reason (missing `z53`, a
changed `pwm*_enable`, a new device number, the bootloader, an unreadable
value), a pump latch with a missing or bad `time=`, an unparsable latch file,
or an unreadable or corrupt `auto-cleared` file never clears by itself. A
missing or empty `auto-cleared` file means no clears yet. Clearing takes an explicit root command; `clear-halt` refuses to
run as any other user and asks you to type `YES`. After you have checked the
cooler:

```sh
cat /var/lib/kraken-lcd/halted                                  # time and both snapshots
sudo /usr/local/libexec/llama-bored/kraken-lcd clear-halt      # refuses non-root; asks to confirm
sudo systemctl restart kraken-lcd
```

## The RGB writer (llama-light)

- **Colour only.** llama-light reads the snapshot and writes lighting frames.
  It has no code path to fan speed, pump, pwm, hwmon, i2c/SMBus or the Kraken
  (fence S15), and its unit has `ReadOnlyPaths=/sys` and no network.
- **A closed opcode table.** The Aura encoder can emit exactly two opcodes:
  `0x35` (set effect channel 1 to Direct mode) and `0x40` (stream up to 20
  LED colours on direct channel 0). **There is no save-to-flash**: the commit
  opcode (`EC 3F 55`) and header configuration (`EC 3E`) are never built, and
  S15 fails if they, or `0x36`, `0xB0` or `0x82`, appear in the source.
- **Nothing is stored on the board.** Direct colours live in the
  controller's RAM. On stop, `ExecStopPost` runs `llama-light restore`, which
  sends one neutral static frame, again without a commit; the board's own
  stored effect returns at the next power cycle.
- **Pinned nodes.** udev (`94-llama-light-hidraw.rules`) gives the
  controller's hidraw node to group `llama-light`, mode 0660, strips
  `uaccess`, and adds `/dev/llama-light/aura`. It does the same for the
  keyboard's lighting interface as `/dev/llama-light/keyboard` (below). These
  two links are the unit's only `DeviceAllow=` entries. Before opening, llama-light checks in sysfs that the node is
  HID `0003:0B05:18F3`; after opening (write-only) it checks with `fstat`
  that it opened that character device.
- **Bounded output.** Every LED is capped at `brightness_max` (default 80 %),
  which also limits header current, and frames are sent at most `fps` times
  a second, only when they change.
- **Keyboard: a closed encoder on the lighting interface.** udev pins only
  the STRAFE RGB MK.2's interface 1 (vendor usage page `0xFFC2`) to
  `/dev/llama-light/keyboard`; llama-light re-checks the usage page before
  opening it. Typing uses another interface and evdev, and is untouched. The
  encoder can emit four report shapes: software mode and hardware mode
  (`07 05`, a RAM mode switch), a colour stream packet (`7F`) and a 24-bit
  channel commit (`07 28`). Reset, special-function, firmware, poll-rate,
  key-routing, hardware-profile and stored-lighting writes, and all reads,
  are never built, and S15 fails if their bytes appear. On stop,
  `llama-light restore` sends hardware mode, so the keyboard shows its own
  lighting again. Unplugged: logged once, retried every 10 s.

## The network exporter (llama-metrics)

- **Only llama-metrics and llama-cast listen (S16, S18).** No other crate
  names a listening socket or `bind`. The exporter binds exactly once, and
  the unit pins the port with `SocketBindAllow=tcp:19477` /
  `SocketBindDeny=any`.
- **Two copies of the allowlist.** The config's `allow` is checked in process
  before a byte is read; the unit's `IPAddressAllow=` (with
  `IPAddressDeny=any`) makes the kernel enforce the same list. `/0` and
  networks with host bits set are refused. The shipped example admits
  loopback (`127.0.0.1/32`) only. Add the Prometheus host's `/32`.
  `llama-metrics check` reads the unit and its `*.conf` drop-ins (file-name
  byte order; an empty `IPAddressAllow=` clears the list) and warns when
  that effective set disagrees with `allow`. `run` does not read the unit.
- **Nothing sensitive to reach.** `run` reads only the snapshot (which carries no
  llama text) and its config. `check` also reads the systemd unit and its
  drop-ins, read-only. It runs as its own user. The unit gives it
  `PrivateDevices=yes`, no `/proc` beyond its own and no `/sys`
  (`InaccessiblePaths=/sys`). That it makes no outbound connections, opens no
  hidraw or USB node and writes no files is enforced in code by fence S16;
  the unit's `IPAddressAllow=` admits the allowed range in both directions.
- **Strict HTTP.** `GET /metrics` only; request-line, head-size and
  header-count caps; one deadline for the whole head; a fixed worker pool
  (`max_conns`) with `503` beyond it. No body is read.
- **Off by default.** The installer never enables it and never touches the
  firewall.

## The TV stream (llama-cast)

- **Off by default.** The installer installs it but never enables it.
- **What it can reach.** It reads tty11's screen buffer (`/dev/vcsa11`,
  read-only, through the `llama-view` group), the console font, the machine
  id (to derive a stable device id; the id itself is never sent), its
  config, and llama-watch's config (read-only, to see whether tty11 is
  showing prompt text). It writes no files and connects to nothing. Fence S18 pins all of
  this in the source: one TCP listener and one UDP socket on port 1900, no
  outbound connection, no `/sys`, hidraw, USB or NVML, and exactly one
  process spawn: the configured `ffmpeg` with a fixed argument list and an
  empty environment, no shell.
- **Two copies of the allowlist,** as for llama-metrics: `allow` is checked
  in process before a byte is read (and before answering discovery), and
  the unit's `IPAddressAllow=` (plus the SSDP multicast group) with
  `IPAddressDeny=any` makes the kernel enforce it. `SocketBindAllow=` pins
  the stream port and UDP 1900.
- **Strict, small HTTP.** Fixed paths, request-line, head, header-count and
  body caps, deadlines, a client cap (one `ffmpeg` per viewer), and only the
  DLNA actions a player needs.
- **By design, anyone in `allow` can watch tty11,** including the IN/OUT
  text when `[tty] show_text` is true. New watch.toml files default it to
  false; an omitted key is treated as on (a mixed-version install may still
  default it on). The shipped `allow` is loopback. Add the TV's `/32`, or
  set `show_text = false`. With text left on or omitted, or when watch.toml
  cannot be confirmed, `check` and `run` refuse unless `stream_text = true`.
  Frame mode (`source = "frame"`) reads none of this and needs no
  `stream_text` opt-in.
  One source address holds `max_clients_per_ip` streams (default 1). A
  viewer that stops reading is dropped after `stream_idle_timeout_s`
  (default 15 seconds) and its encoder is killed.

## The telemetry renderer (llama-screen)

- **Off by default.** The installer installs it but never enables it.
- **Content-free input.** It reads only the validated
  `/run/llama-watch/snapshot.json` and `dash.json` (neither carries prompt
  or response text), its own `screen.toml`, and connected DRM state. It has
  no path to llama text: it opens no network socket, no USB/HID node, no
  NVML handle and no `/sys` entry; fence S20 pins this in the source and in
  the Cargo tree.
- **Write surface.** At most one file: the atomic
  `/run/llama-screen/frame.rgb` (`0640 llama-screen:llama-view`, written
  with `O_EXCL | O_NOFOLLOW` and a same-directory `renameat`). The unit
  grants `DevicePolicy=closed` with only `DeviceAllow=char-drm rw` for the
  dumb buffer, `ReadOnlyPaths=/run/llama-watch`,
  `ReadOnlyPaths=-/run/llama-bored-overlay` (opt-in external `LBFR0001`
  overlay frame read through `SupplementaryGroups=llama-overlay`, disabled
  by default; `kraken-lcd.service` grants the same read-only overlay
  directory and group for its opt-in 320x320 overlay while keeping
  `PrivateNetwork=yes`), `InaccessiblePaths=/sys`, `PrivateNetwork=yes` and
  `IPAddressDeny=any`. `llama-cast` reads the frame through the shared
  `llama-view` group.
- **Failure behaviour.** A missing or corrupt snapshot still paints a full
  background (no crash). `llama-cast check` prints a note when `frame.rgb`
  is absent; in `run` mode `RawFrameSource` holds the last valid frame if
  the file momentarily disappears or fails on a cold start (per stream).
  The renderer exits 2 on an unusable config and the unit does not restart
  it.

## Other failure behaviour

| Event | What happens | The screen shows |
|---|---|---|
| Writer stopped, crashes or panics | `ExecStopPost` runs `restore-stock` | Stock coolant readout |
| Writer hangs | Watchdog (30 s) kills it, then `ExecStopPost` | Stock within about 30 s |
| Upload refused before data is sent | Counted; after `fail_limit` (3) in a row: stock, exit, bounded restarts | Stock |
| Failure mid-transfer | One "show stock", all handles dropped, reopen with backoff | Stock until the next good upload |
| Device unplugged, re-enumerated, resumed | Reopen with backoff, then a fresh upload. If the hidraw node got a new number, the open keeps failing safely until `systemctl restart kraken-lcd` | Ours again, or stock until the restart |
| Bootloader (`1e71:3011`) | No device I/O until restart; recovery is a full power-off | Whatever the device shows |
| Watcher gone or stale | "no data", then stock after 30 s. Never trips the guard | "no data", then stock |
| llama-light stopped or crashed | `ExecStopPost` sends one neutral static frame (no save) | Neutral colour; board effect at next power cycle |
| Aura controller absent or re-enumerated | One log line; looks again periodically without more logs. A new node number needs `systemctl restart llama-light` | Whatever the board shows |
| `light.toml` edited to something invalid | Logged once, ignored; the running mapping stays | Unchanged |
| Snapshot stale (exporter) | Value series dropped, `llamabored_snapshot_stale 1` | n/a |

## Tested finding: frame memory is RAM

The Kraken stores uploaded frames in on-device "buckets". If those were
flash, a high upload rate would wear it out. So before any higher rate was
allowed, a power-cycle test was run on a Z53. One frame was uploaded, the PSU
was switched off for 30 s, and the bucket table was queried read-only after
boot.

**All 16 buckets were empty, and the LCD booted to the stock screen.** Bucket
memory is RAM. Wear is not a concern. Stream mode (10 fps) was then validated
with a watched ramp (about 63 ms per full frame, so a ceiling near 15 fps) and a
6,000-frame soak at 10 fps. A 1 Hz cooling monitor ran throughout and found no
anomalies. Nothing on the device needs cleaning up after uninstall.

## Risks and their status

| Id | Risk | Mitigation | Status |
|---|---|---|---|
| RR1 | "LCD-only" is enforced by our code; the kernel does not filter what a holder of the hidraw/usbfs handle sends | Closed command enum, a single encoder, no raw write path, no `unsafe` or `ioctl`, fences S1/S2, the sandbox, a group-only udev grant, and the cooling guard | **Accepted** |
| RR2 | Some distros leave the cooler's hidraw node world-writable | The installer narrows it to `0660 root:kraken-lcd`, removes ACLs, and verifies | **Closed** |
| RR3 | The device is opened before safety checks | All sysfs checks run before any open; no detach, configure or reset call sites | **Closed** |
| RR4 | Bucket memory might be flash (wear) | Power-cycle test: it is RAM | **Retired** |
| RR5 | A broken runtime could stop `ExecStopPost` from restoring stock | One native binary on glibc; `restore-stock` uses no optional libraries | **Closed** |
| RR6 | The build tree and toolchain are writable by the build user, whose build root installs | The installer refuses a dirty tree, a HEAD that is not an ancestor of the published `origin/main` tip (read-only `ls-remote`, matched to `refs/remotes/origin/main`), a hash mismatch, or a tree whose ancestors, the `target/` directory, `target/check-provenance.txt`, or the files inside `scripts/`, `packaging/`, `target/release/`, and `.git/` are not root-owned, are symlinks, are group- or world-writable, or carry a named POSIX write ACL. `find` and `getfacl` must both succeed; a missing or failing command is a refusal, not an empty result. `.git` must be a real directory. On a root-owned sticky `TMPDIR` leaf, mirrored `group::` and `other::` lines are allowed. `TMPDIR` (or `/tmp`) must be root-owned; only its leaf may be group-writable, and only with the sticky bit. The review runs git in a clean environment, pins `safe.directory` and `core.sshCommand` to `/usr/bin/ssh -F /dev/null` with `ProxyCommand` and `LocalCommand` off, and refuses `refs/replace`, a gitfile, `commondir`, grafts, alternates, `.git/config.worktree`, `[include]` or `[includeIf]`, or a repo `sshCommand`, `insteadOf`, `worktree`, or `worktreeConfig`. When `/etc/llama-bored/allowed_signers` is present, that tip's SSH signature must verify; a symlink there is refused, and the file and its parent must be root-owned, not group- or world-writable, and free of a POSIX write ACL (`getfacl` must succeed). When `/etc/llama-bored/allowed_signers` is absent (the default), `ls-remote` provides publication-provenance against local accidents only (relying on the origin/TLS response) rather than cryptographic origin authentication. Root never runs git or cargo. This protects against accidents. It does not protect against a fully compromised root, or a compromised origin that holds a trusted signing key. A local `refs/heads/main` by itself is not the anchor | **Accepted** |
| RR7 | A class-wide `DeviceAllow=char-hidraw` would let the writer open every hidraw node (keyboards and so on) | Closed by pinning: udev adds `/dev/kraken-lcd/hid` for the cooler's node only, the writer unit's single hidraw grant is `DeviceAllow=/dev/kraken-lcd/hid`, and the installer checks that the symlink resolves to that node. The writer cross-checks the node against the cooler's sysfs path before opening it (S1). Trade-off: after a USB re-enumeration the writer needs a restart | **Closed** |
| RR7b | The Aura controller's and the keyboard lighting interface's hidraw nodes may also be world-writable or `uaccess`-tagged by distro or OpenRGB rules | `94-llama-light-hidraw.rules` sorts after them, sets `0660 root:llama-light` and strips `uaccess`; the unit is pinned to `/dev/llama-light/aura` and `/dev/llama-light/keyboard`. Both are checked against sysfs before the open and `fstat` after it; the keyboard's usage page is checked too | **Closed** |
| RR7c | The writer unit's usbfs grant, `DeviceAllow=char-usb_device rw`, covers every USB device node, not only the cooler's | `71-kraken-lcd.rules` gives only the cooler's usbfs node to group `kraken-lcd`, mode 0660; other USB nodes keep root ownership and their distro modes. The writer opens only the bus and device number it resolves from the cooler's sysfs directory | **Accepted** |
| RR8 | While HALTED, our last frame can stay on screen and look live | Deliberate: no device I/O beats a fresh screen once cooling looks wrong. CRITICAL log, `systemctl status` | **Accepted** |
| RR-LV1 | Prompts and outputs are readable on tty11 (and through llama-view) by anyone at the console, KVM or remote console, or in the `llama-view` group | `[tty] show_text = false` (or `llama-watch run --no-text`) removes the IN/OUT panels, the watcher stops keeping llama text at all, and the header shows "text off". The install skill asks the operator. Text appears only if `LLAMA_SERVER_SLOTS_DEBUG=1` is on. Tails only, no scrollback, and the VT is cleared on stop | **Operator's choice** (default: shown) |
| RR-LV2 | With `LLAMA_SERVER_SLOTS_DEBUG=1`, llama-server's `/slots` returns whole prompts to **anyone who can reach llama-swap** | Keep llama-swap bound to loopback, or put a proxy in front that blocks any `slots` path for other clients. llama-watch must reach llama-swap directly | **Operator's responsibility** |
| RR-LV3 | The watcher unit ends any other session on tty11 | tty11 is reserved for the dashboard (`Conflicts=` the tty11 getty) | **Accepted** |
| RR-LV4 | LCD numbers other than coolant, the RGB colours and the exported metrics come from the watcher; a compromised watcher could show plausible false values | Separate sandboxed uid with no device access. Coolant, the guard and the latch use only the writer's own reads; colours are capped by `brightness_max` and `fps` | **Accepted** |
| RR-L1 | An RGB write path next to fan headers could be misused to change fan behaviour or persist settings | Colour-only crate (S15), two-opcode encoder with no save/commit, no i2c/hwmon/pwm, `ReadOnlyPaths=/sys`, one pinned node, restore without commit | **Closed** |
| RR-L2 | Direct mode overrides the board's stored effect while llama-light runs | By design; nothing is saved, and the stored effect returns at the next power cycle | **Accepted** |
| RR-M1 | llama-metrics is reachable from the LAN | Off by default; in-process allowlist plus `IPAddressAllow=`; pinned port; strict HTTP limits; no device, `/sys` or outbound access (S16). Opening the firewall is the operator's step | **Operator's choice** |
| RR-C1 | llama-cast shows tty11 (possibly prompt and output text) to the LAN | Off by default. The shipped `allow` is loopback; add the TV's `/32`. While `[tty] show_text` is true, or omitted (a mixed-version install may still default it on), or when watch.toml is missing, unreadable, or unparseable, `check` and `run` refuse unless `stream_text = true`. watch.toml is opened with `O_NOFOLLOW`. One source address holds one stream by default, and a client that stops reading is dropped. In-process allowlist plus `IPAddressAllow=`; pinned ports; strict HTTP; no outbound, `/sys` or device access beyond read-only `/dev/vcsa11`; one fixed `ffmpeg` spawn (S18) | **Accepted** |
| RR-S1 | llama-screen reads the dashboard files and paints a monitor or a cast frame | Reads only the content-free snapshot/dash plus its config and DRM state; no network, USB/HID, NVML, `/sys` or path to llama text (S20). Writes at most an atomic `0640` frame under `/run/llama-screen`; the unit allows only `char-drm`, `ReadOnlyPaths=/run/llama-watch` and no address family beyond `AF_UNIX`. Off by default | **Accepted** |
| RR-M2 | Scrapers learn model names, tuning tokens and activity patterns | Numbers and allowlisted names only, never prompt or output text (the snapshot has none). The shipped `allow` is loopback; add the Prometheus host's `/32` and keep `IPAddressAllow=` in step (`llama-metrics check` warns when they differ, after canonicalising a bare address, a CIDR, and the loopback name; a drop-in that names a regular file is included) | **Accepted** |

## If you are changing the code

- Adding a device command is a design change, not a patch. It needs a new
  safety review, and fence S2 will fail until the allowlist is changed on
  purpose.
- The writer crates must never gain a network or NVML dependency (S10, S11,
  S15). Adding an Aura opcode is a safety review, like a Kraken command.
- Only llama-metrics and llama-cast may listen (S16, S18); llama-screen opens no socket at all (S20).
- The snapshot schema is frozen at v1. Any change bumps `schema`.
- Record `pwm*_enable`, pump rpm and coolant before and after any
  device-facing test. `scripts/cooling-snapshot.sh` prints one line, and
  `scripts/ramp-monitor.sh` is a 1 Hz monitor for longer runs. Both are
  read-only.
