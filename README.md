# llama-bored

**It's for watching when you're bored waiting on your agent.**

Live telemetry from a local-AI box on Linux: llama.cpp through
[llama-swap](https://github.com/mostlygeek/llama-swap), GPU, CPU, power and
temperatures. It shows up on a full-screen tty11 dashboard, on the 320x320
round LCD of an NZXT Kraken Z cooler, on your case RGB, and on a Prometheus
endpoint. Your agent runs a 20-minute job on a local model; you get something
to look at while it does.

It never touches the pump or fans. Everything it draws on hardware is colour
and pixels, through small closed command sets.

It needs Linux with systemd. Everything else is optional: an NZXT Kraken Z
(`1e71:3008`) for the LCD, NVIDIA, llama-swap, ASUS Aura and the Corsair
keyboard. Without a Kraken Z the installer sets up everything except the
LCD writer.

<p align="center">
  <img src="docs/media/kraken-lcd.gif" width="560" alt="The Kraken LCD while a 27B model decodes: the activity gauge in the redline, the current 24 tok/s over the tokens chart">
</p>

<p align="center">
  <img src="docs/media/tty11.gif" alt="The tty11 dashboard during the same 15 seconds: OUT scrolls a short story as the model writes it, the RECENT context bar and SLOTS fill as tokens arrive">
</p>

<sub>Both recorded from the same 15 seconds on a real box: a 27B model on
llama.cpp writes a long short story, the text scrolling live in OUT while
the in-flight RECENT row, SLOTS and the KV line grow. The LCD
frames are rendered by kraken-lcd from recorded snapshots and set into a
drawn pump-head scene; the tty11 frames come from the console's own screen
buffer (192x60 with the 10x18 font).</sub>

## Components

| Binary | Unit | What it does |
|---|---|---|
| `llama-watch` | `llama-watch.service` | The **single reader** of host and llama state. Draws the tty11 dashboard (Ctrl+Alt+F11 from a graphical session, Alt+F11 from another console) and publishes a validated snapshot to `/run/llama-watch/snapshot.json` at 10 Hz |
| `llama-view` | none | Read-only mirror of tty11 for tmux or SSH (group `llama-view`) |
| `kraken-lcd` | `kraken-lcd.service` | Draws the snapshot on the NZXT Kraken Z LCD. LCD only, no network |
| `llama-light` | `llama-light.service` | Sets ASUS Aura and Corsair keyboard RGB colours from the snapshot. Colour only, no network |
| `llama-metrics` | `llama-metrics.service` | Prometheus exporter on port 19477 (`llamabored_*`). Off by default |
| `llama-cast` | `llama-cast.service` | tty11 as a live video for TVs on your LAN (DLNA). Off by default |

`llama-core` is the shared library: the snapshot schema and its validator, the
name sanitiser, logging.
Every reader refuses a snapshot over 32 KiB, the cap llama-core sets (16 KiB
before #84); after an upgrade, restart every unit so no older reader meets a
larger snapshot.

**Engine.** tty11's header always names the inference engine serving the
shown model: `llama.cpp`, `SGLang`, `vLLM`, `Strata`, `tqLLM`, `OpenAI-compatible`
(a llama.cpp fork is `llama.cpp`); with no model loaded it says
`engine --`. Its settings are in the SETUP block (below). While the shown
model is llama-swap `starting` or `stopping`, the word is `LOADING` or
`STOPPING` (yellow on black) and `slots` is `--`. `swap` is `loading M:SS`
while any model is `starting`, otherwise `stopping M:SS` while any is
`stopping`, otherwise `none`, counted from when llama-watch first saw that
state (`H:MM:SS` past an hour; the longest when several models are in it).
A `ready` header shows that swap, not `none`, while another model is
starting or stopping. `GPU BUSY` shows only when llama-swap has answered
and lists no model, and no job view is up: a compute process holding
256 MiB or more makes the word `GPU BUSY` (yellow on black). The model
field reads `outside llama-swap`, and the engine field names the largest
such process and its memory (`llama-server 22.4 GB`, or `pid N 22.4 GB`
when the name cannot be read). `slots` and `swap` are `--`. A process
under 256 MiB is ignored.
A harness can write a job status file
([`docs/job-status.md`](docs/job-status.md)) to get the job view with its
own progress instead of this one-line header. After `slots` and `swap`, a
llama-swap build with model claims shows who holds what (#128, #167): the
GPU reservation (`gpu bakeoff · hold until 10-21 21:01 · batch window
for queued model runs`, with `external`, `draining`, `in use` or ` 4:12
left`), then every model claim, the header model's first (`claim
eval-runner on qwen-27b · in use`, `guest opencode on qwen-27b ·  4:12
left` for a claim under someone else's reservation, `hold operator on
tiel-coder · until 21:30 · overnight eval`), then for ten minutes each
claim the reservation's holder displaced (`displaced tiel-coder ->
qwen-27b by bakeoff 21:09`). Short of room, the reasons are cut, then
dropped; then the header model's `on <model>`; then the label words; then
the last items fold into `+N more`. A holder is never cut. The countdown
keeps five cells up to `99:59`. Nothing claimed or reserved, or a
llama-swap that never says, leaves the header as it is. The LCD
starts the line under the model name with the short name (`llama.cpp`,
`sglang`, `vllm`, `strata`, `tqllm`, `openai`) and drops the quant first when space
is short.
The exporter carries the wire word (`llamacpp`, `sglang`, `vllm`, `strata`,
`tqllm`, `openai`) as the `engine` label on every per-model series (see
**llama-metrics** under Features).

**Speeds.** RECENT's PROMPT and GEN tok/s come from llama-swap, which has
them only for llama.cpp. For a vLLM request they are measured by the
engine instead and marked `~` (`~2,134`, `~41.3`): llama-watch reads vLLM's
per-request prefill and decode time histograms on every metrics poll and
gives a new row the speeds of the requests that finished around it —
uncached prompt tokens over prefill time, and generated tokens after the
first over decode time (speculative decoding included). If several
requests finished in that window, the row shows their average; if none
did, it keeps `--`. Nothing is derived from DURATION. SGLang reports no
per-request prefill or decode time. A finished row is filled only when
one streaming request was alone in the engine and the row's prompt,
output, duration and end time match that window. The duration is the
engine's end-to-end time plus llama-swap's overhead: at least 0.1 s
under it, and at most the larger of 0.5 s and two percent over it.
The timestamp is the end time truncated to the second. That second
fits a finish when it is after one second before the scrape that
preceded the finish, and at most 0.5 s after the scrape that showed
it. Only one row and one clean finish may fit. A row is filled only
when its request was the only one the engine finished within a few
seconds, and it is filled a few seconds after it ends. llama-swap and
llama-watch run on one host, so the two clocks agree. A row for which
the engine has no request, matching another request alone in that
window in lengths and duration, cannot be told apart. The fill is the cached tokens,
prompt tok/s of the tokens that were not cached over the time to the
first token, and generation tok/s of the tokens after the first over
the rest of the request. The rates are marked `~`,
the same way as vLLM. The cached count is not: the column is a fixed
width and a prefix would be clipped. A non-streaming request gets the
cached count only; both rates stay `--`. Without an `is_streaming`
label on the first-token series, only the cached count is filled. The
prompt rate stays `--` unless that request's own queue time is known
and is at most five percent of its time to the first token. The queue
histogram steps when a request leaves the queue, so the step is kept
from then and matched to the finish in order from the last idle scrape;
a step that was not a single departure, or that cannot be tied to this
finish, is not used. The prompt rate is shown only while the engine's
queue count and request count agree at an idle point, so on an engine
whose queue count runs ahead of its request count it stays `--`.
The cached count and the generation rate stay. A value llama-swap
already reported is never replaced (tqLLM's prompt rate is the one
exception, #180: see **tqLLM** under Features).
A missing cached count is still filled, and so is a rate the row did
not report. Two requests, a second request running, a counter that
went backwards, a missed scrape, or a row that does not match fill
nothing. An engine with no `cached_tokens_total` series fills nothing.
The same window speeds are at the end of the model's backend line on
tty11 when it fits;
the exporter carries the counters they come from instead
(`llamabored_model_prefill_seconds_total` and friends, see
**llama-metrics** under Features). Strata reports no histograms
but its lifetime `totals` (#54): prefill = Δ(prompt − reused tokens) ÷
Δ`prompt_ms`, decode = Δoutput tokens ÷ Δ`decode_ms` (every output token,
as Strata times them), over the same windows; a total going down is a
restart and its new totals are the window. Its RECENT rows keep
llama-swap's own speeds.

## Features

**llama-watch and tty11** (10 fps, bundled Hack console fonts: 12x24, 12x22, 10x18)

- Spectrum meters for CPU, GPU, VRAM, MEM, POWER and LOAD, and an **ACTIVITY** row that
  names its source (`gpu`, `cpu` or `util`).
- Prompt and generation tok/s, and a token chart in eighth-block bars
  (generation up, prompt down, newest on the left), log-scaled to
  `gen_ceiling_tps` and `prompt_ceiling_tps`.
  Each column is `tty.chart_bucket_s` seconds (default 2): generation is
  the tokens decoded in that span, prompt the mean of the per-tick rates.
  The chart sits after RECENT (above IN/OUT when text is on).
- **SLOTS:** per-slot context fill and a context-history sparkline (6 h by
  default) with a marker where a context dropped, labelled by best-guess
  reason from token counts: `c` compacted (same conversation, mostly
  cached), `n` new conversation, `e` evicted (a conversation came back with
  nothing cached), red `v` unknown.
- **RECENT:** the last requests across the full width, with timestamps, a
  context bar per request, and in-flight rows while a request runs (below).
- **IN / OUT:** the live prompt and output tails of the busy slot. IN strips
  chat-template tokens by default. For SGLang, vLLM and other servers
  without `/slots`, IN/OUT show the last finished exchange from llama-swap's
  request captures (when its `captureBuffer` is on; read up to 2 MiB per
  capture). Turn all text off, captures included, with `show_text = false`.
- **TEMPS:** every temperature the host exposes, one row per device, with
  allow and block lists (see **TEMPS and FANS** under Configuration).
- **FANS** (optional): read-only rpm and pwm of discovered fans, with the
  same allow and block lists.
- The model's full name and engine in the header, and a **SETUP** block with
  the loaded model's settings (below).

**Context bar.** RECENT's bar (#75, #96) shows how much of the model's
context each request used, as three runs in a row, each a fixed colour:
cached input (blue), new input (input minus cached; cyan, drawn a step
lower than the other two) and output (yellow). The full width is the
model's context size (`n_ctx` from the engine or the launch command,
remembered after the model unloads), so a cell is `n_ctx / width` tokens,
linearly. A whole cell is `▇`; a run's last cell, if it is not whole, is
the fraction of a cell in eighths, floored to at least `▂` for any tokens
at all, so a run is never invisible. The new run's cells sit a step
lower — a whole one is `▄`, a partial one `▂`/`▃` — so cached, new and out
read as three distinct steps rather than one continuous colour run. The
RECENT header row carries the key (#96) in the same place a rainbow strip
used to: `▇cached ▇new ▇out`, each mark in its run's colour and its label
dim (`▇cach` below 17 columns of bar, `▇c ▇n ▇o` when narrower). The colours are a function of the
counts only, except for the head spinner below: a finished row's colours
never change. Empty cells are a dim baseline. A request at 90 % of the
context or more gets a bright yellow `!` after its bar (a step brighter
than the out run, since out is yellow too). Without a context size the
bar is scaled to that row’s own length and marked `~`; this does not claim a context capacity. With
`chart_glyphs = "halves"` the heights fall back to `▄` (and the header
key's mark with them) and the colours carry the rest. A cached count the
engine did not report is `--`. On a finished row the prompt is one dim
run in that same grey, not all new. On an in-flight row the done and
pending runs and the prefill cursor stay as they were when an omitted
count was read as zero; CACHED and NEW are `--`. A reported 0
stays 0 and the prompt is all new.

**Head spinner** (#96). An in-flight row's growing run — new while it is
still in prefill, out once it decodes — carries a one-cell cursor at its
leading edge: a full `▇` that cycles red, light green, white, magenta
one step per poll in which that run's token count actually rose, not per
frame, so it never spins on a repeat of the same numbers. If the growing
run is still empty (decoding has just started, or prefill has not
computed anything new yet) the cursor is a single cell on its own. A
finished row never spins.

PROMPT is the whole prompt, CACHED its reused part, NEW the saturating difference, and OUTPUT the generated tokens. READ t/s and WRITE t/s are the prefill and decode rates. When CACHED is unknown, NEW is `--` as well.

For the whole prompt and cached part (#82):
llama-swap's `input_tokens` leaves the cached tokens out for llama.cpp
and Strata (it takes their `timings`) and counts them for vLLM, SGLang
and any OpenAI `usage`, so llama-watch reads it per engine, in one place,
for IN, CACHED, the bar, the per-model prompt counters, the in-flight
handover and the reset matching. A row of a model this run never saw
loaded reads as the OpenAI form unless its cached count is above its
input, which only the other form can give. A cached count the row did
not report prints `--` under CACHED. A reported 0 prints `0`.

```text
 RECENT TIME      SOURCE      MODEL      PROMPT   CACHED    NEW OUTPUT  ...    DUR ▇cached ▇new ▇out
>       18:47:20              Qwen 35B  69,632+   61,440  8,192      0  ...  36.4s ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▄▄▇▁▁▁▁▁ pp
   4822 18:47:01  192.0.2.83  Qwen 35B   91,204   88,960  2,244    612  ...  13.2s ▇▇▇▇▇▇▇▇▇▇▇▇▄▂▃▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁
```

The first row is a llama.cpp request in prefill (#78): `/slots` gives
what the slot holds so far, 61,440 reused and 8,192 computed, a lower
bound of the prompt, so IN has a `+` and the bar no target.

**In-flight rows.** Where the engine reports a request while it runs, it
is RECENT's top row until llama-swap's finished row replaces it (never
both): llama.cpp from `/slots` (one row per busy slot, at most half the
rows), Strata from its `live` report. IN is the whole prompt, CACHED the
reused part, OUT the tokens so far, DUR the time since it was first seen;
READ and WRITE are live engine rates when known, marked `~`; llama.cpp does not report a live prefill time, so its in-flight READ is `--`. The headline uses its last five completed request prefill rates instead. During prefill the new run
fills, poll by poll, toward the rest of the prompt drawn as a sky-blue low
line. llama.cpp's `/slots` does not give the prompt's length, so its
prefill row shows only what the slot holds so far, IN with a `+`
(`69,632+`) and no low line; it turns exact when decoding starts. The
prefill row is marked `pp`, with the SLOTS reset letter (`c`, `n`,
`e`) when a context reset just made it start from zero; then `gen` while
it decodes. The row holds the latest poll's numbers, nothing in between.
OpenAI-compatible servers report no per-request progress: their newest
finished row is marked `gen` while the model generates, as before.

**vLLM and SGLang in flight** (#80). While llama-swap answers (since
#167; before, while a model was loaded), llama-watch keeps one connection to llama-swap's `GET /api/events` (Server-Sent
Events, on a thread of its own so it never holds the poller; lines and
frames capped at 256 KiB, the ~100 KB log history v256 sends on connect
read through and dropped; reconnect after 1 s, doubling to 30 s; one
fresh session every 2 minutes). Its `inflight` frames list every request
llama-swap is serving; each vLLM or SGLang one is an in-flight row: `pp`
until llama-swap has streamed a byte of the answer, then `gen`; DUR from
the start llama-swap gives (`elapsed_ms`).
Tokens come only from reads that happen anyway, through the fresh gate,
so a row changes when a read does and never in between:

- **vLLM**: each `/metrics` read shares the deltas of
  `generation_tokens_total`, `prompt_tokens_total` and
  `prompt_tokens_cached` since the read before among the requests in
  flight in that window (or `num_requests_running`, if more). One request
  gets exactly its own; several get an even split, drawn `≈`. vLLM counts
  a prompt (cached part included) when its prefill completes, so IN and
  CACHED are `--` until then; OUT counts from the first read. A window in
  which no request is listed stays open up to 5 s, so a request the stream
  lists a moment late still gets its first tokens; one first credited
  after it had already run a window is a lower bound, drawn `≈`.
- **SGLang**: its `/metrics` gauges lag up to 40 decode steps, so for a
  model with a request in flight each metrics round also reads
  `/v1/loads?include=core` (computed on demand; its per-DP-rank entries
  summed): `num_used_tokens` is the bar (the KV the request holds) and
  `gen_throughput` GEN, shared evenly and drawn `≈` when several run. IN,
  CACHED and OUT are `--`: SGLang reports none per request.
- Before any read has credited it, a row shows DUR and llama-swap's byte
  count in the bar's place (`streaming 4.1 kB`), no bar.

llama-swap's in-flight id is not its activity id, so the finished row
takes over by model and order: an exact vLLM prompt matches its own row,
any other ended request the oldest later row of its model no other flight
took; never both, never twice.

```text
  RECENT TIME      MODEL           IN   CACHED    OUT  PROMPT     GEN    DUR
>        23:52:59  bonsai-sg       --       --     --      --      --   0.4s streaming 4.1 kB            gen
>        23:52:58  bonsai-sg       --       --     --      --   ~41.5   1.2s ▄███████████████_______ gen
>        23:52:57  qwen-vllm       --       --    ≈12      --      --   2.3s ▄______________________ pp
>        23:52:51  qwen-vllm    9,000    8,192     64      --      --   8.8s ▄██▄▄__________________ gen
```

**Strata in parallel mode** (`batch_slots` of 2 or more, #81): each busy
batch slot is its own in-flight row, from `live.slots[]`: IN its prompt
(exact from the start), OUT what it generated, GEN its `tok_s`, DUR its
own `elapsed_s`, and no cached part until llama-swap's row says. Strata
gives prompt progress (`prompt_read` / `prompt_total`) for the newest
request only, so that slot's prefill row fills toward a target and any
other slot still reading shows its prompt without one. A slot whose
prompt changes, or whose clock or output goes back, runs a new request.
Each finished row replaces exactly one flight, oldest first, and a
replaced flight never comes back for a late poll. SLOTS gets one line per
slot: an idle slot's held tokens on its ctx meter, a busy one's prompt
(`7,853/7,853` once decoding, the newest request's `1,024/5,965` while it
reads, `--/5,965` for another reading slot) and what it generated; the
model's request cap is the slot count.

```text
  SLOTS  prompt processed                         decoded
  s0 gen ▐█████████████████         7,853/7,853   51 tok                ctx ▐░░░░░░░░░░░ 7k/262k
  s1 gen ▐██░░░░░░░░░░░░░░░         1,024/5,965   0 tok                 ctx ▐░░░░░░░░░░░ 5k/262k
  strata  running 2/2 · queued 0
          reading · prompt 1,024/5,965 (17 %)

  RECENT TIME      MODEL       IN   CACHED   OUT  PROMPT     GEN    DUR
>        23:52:59  flash    5,965        0     0    ~900      --   0.4s ▄________________________ pp
>        23:52:58  flash    7,853        0    51      --   ~34.4   1.7s █▄_______________________ gen
```

**KV cache.** Each loaded model's KV cache across all its sessions, and
its capacity, is one item on its SLOTS engine line (#79): the line a
vLLM, SGLang or Strata model already has, and for a llama.cpp model a
`llamacpp` line under its slot rows (which sits beside SETUP, so short
screens lose no RECENT row to it):

```text
  SLOTS  prompt processed                 decoded
  s0 gen ▐█████████       91,204/91,204   612 tok      ctx ▐███░░░░░░░░ 91k/262k
  llamacpp  KV 91k/262k tok shared 35 % · 1 session
  sglang  running 1/4 · queued 0 · KV 75k/204k tok 37 % · +31k cached · hit 50 %
  vllm  running 1 · queued 0 · KV ≈77k/187k tok 41 % · hit 75 % · …
  strata  running 1/1 · queued 0 · KV 6k/524k tok 1 % · 2 sessions
```

- **llama.cpp**: in use is the sum of every slot's held tokens (`/slots`
  `n_prompt_tokens`; an idle slot keeps its context until llama-server
  clears it). With a unified cache (`--kv-unified`, or no `-np`: an
  automatic slot count turns it on) every slot reports the whole pool as
  its `n_ctx`, so the capacity is one slot's `n_ctx` and the line says
  `shared`; with `-np N` and no `--kv-unified` each slot has its own part
  and the capacity is their sum (`--kv-unified-per-slot` caps each slot:
  the sum, at most `-c`). When the launch command cannot be read, the
  cache is assumed unified if every slot reports the same `n_ctx`, shown
  `shared?`. Sessions are the slots holding tokens. Current llama-server
  (b11429 on) no longer exports `kv_cache_usage_ratio`.
- **vLLM**: capacity is `cache_config_info`'s `kv_cache_size_tokens` (else
  `num_gpu_blocks` × `block_size`); in use is `kv_cache_usage_perc` ×
  capacity, block-rounded, so it is marked `≈`. vLLM counts prefix-cached
  blocks no request holds as free, so there is no cached figure.
  `engine:kv_tokens`, `engine:kv_blocks` and `engine:kv_max_concurrency`
  are there for `[setup]` rules.
- **SGLang**: `kv_used_tokens` in use, `kv_evictable_tokens` (the radix
  cache) as `+N cached`, `max_total_num_tokens` as capacity. These gauges
  lag the scheduler by up to 40 decode steps. `token_usage` is no longer
  read: it is the fullest of the attention, sliding-window and Mamba
  pools; without the token gauges the fill is `full_token_usage`.
- **Strata**: capacity is `kv.total_tokens` (else `context` × `batch_slots`,
  1 when absent); in use is `kv.used_tokens` (else the sum over `live.slots`
  of each idle slot's `held_tokens` and each busy slot's prompt plus
  generated tokens). `strata_telemetry.v1` servers also report
  `kv.utilization_pct` (used as the fill ratio when present) and rolling
  `kv.prefix_hit_pct`.

`≈` is in the bundled fonts and in eurlatgr.

**SLOTS progress.** A llama.cpp slot's count is the prompt tokens it
computed beyond the cache against the whole prompt once it decodes
(`11,000/91,000`, the bar full: cached and computed make the prompt). In
prefill `/slots` gives no prompt length, so the count is against what the
slot holds so far, a lower bound (`8,192/69,632+`), and the bar stays
empty (#82). A new task whose reused prefix (`n_prompt_tokens_cache`) is
far below what the slot held is a context drop by the usual rule (over
30 % and 2,000 tokens), counted and marked on the sparkline, even when its
prompt grew past the old context before the first poll that saw it.

**SETUP.** Under the meters (one per row since #52), tty11 shows the
settings of the model generating now, or else the one RECENT saw last:

```text
  CPU           41 %  16c  ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
  GPU                97 %  ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇░░
  VRAM       22.8/24.0 GB  ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇░░░
  MEM        38.1/62.6 GB  ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇░░░░░░░░░░░░░░░░░░░░
  POWER         312/350 W  ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇░░░░░░
  LOAD               70 %  ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇░░░░░░░░░░░░░░░
  ACTIVITY 42 % gpu 312 W  ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░

  SETUP  qwen3.6-35b-a3b · Qwen 35B                                         +1
    engine   llama.cpp · UD-Q4_K_M · fa on
    ctx      262,144 · kv q8_0 / q8_0
    experts  16 layers in RAM
    spec     draft-mtp · n-max 3
    think    budget 24,000
```

The title is the llama-swap model id, then its `name` when that fits, and
`+N` when N more models are loaded. Each row is a setting read from the
model's llama-swap launch command, or from what the engine reports (KV
dtype, block size and prefix caching from vLLM's `cache_config_info`,
Strata's context, KV and the rest of its `engine` settings, live
speculative acceptance `acc 3.6/step · 65 %`). A Strata model reads:

```text
    engine   Strata 0.1.41 · Q4_K_M
    ctx      262,144 · kv q8 · resident 24,576
    experts  cache 14.6 GiB · 7,200 slots · hit 87 % · pcie 9 %
    spec     depth 5 · mtp 3 · lookup 2 · min-p 0.40 · 70 %
    serve    pcie 0.60 · arena 40.5 GiB · 12 workers · conv cache off
```
A value nothing set is grey (`kv f16`, `full GPU`, `spec none`). Which
settings show is configuration: see **SETUP rules** under Configuration.
The block has six rows (title included) up to 59 rows and nine from 60;
rows that do not fit drop from the bottom, and items that do not fit drop
from the end of their row. On a row that holds a text value, items after
it drop before the text is cut. Under 48 rows it uses only the rows beside
SLOTS, so the short-screen panel order is unchanged. With nothing loaded,
or llama-swap down, it is gone.

On the dashboard with the gauge grid (#163), SETUP sits by width (#177).
From 192 columns it is beside the GEN and PROMPT digits, where the glance
block was: from column 64 on the headline's top row, over the headline's
rows, up to one column short of the left half's end, with its labels and
values at the offsets it has under SLOTS, and it is not drawn under SLOTS
as well. A row whose items do not fit wraps whole items onto the next
line in the value column while rows remain, breaking at a ` · `, so
`kv q8_0 / q8_0` wraps as one unless it alone is wider than the room; an
item wider than the room has a line of its own and is cut with `…`. Rows
that do not fit drop. The title's `+N` counts them, the rows cut short
(trailing items left out on their last line), and the other loaded models;
a row whose one item left is cut with `…` is drawn and not counted. Under
192 columns the spot beside the digits stays empty and SETUP takes the
rows left under SLOTS, one line a row; there `+N` counts the rows cut
short and the other models.

The meter bars are whole cells of `▇` (lower seven eighths) when
`tty.chart_glyphs = "eighths"`, which needs the llama-hack font, so
stacked bars keep a gap; with `"halves"` (a console font such as eurlatgr,
which has no `▇`) they use `▄`. 4K screens (90+ rows) keep their two-row
bars.

The right-hand gauges are solid `▄` bars, the same on tty11, in the grid
file, in llama-view and in the llama-cast stream (#170). Each temperature
gauge is one TEMPS row, labelled with its name, and shows the reading
nearest its own limit: the highest gauge percent against that sensor's
warning and critical points, ties to the hotter one (#177). With
`tty.bar_segments = true` each lit cell is one pixel column short, so a
hairline shows between cells (#165): the grid file carries U+E584, tty11
draws it with a llama-hack font (`chart_glyphs = "eighths"`) and `▄` with
eurlatgr, llama-cast draws the gap itself, and `llama-view --segments`
draws it for a terminal font that has the glyph (`▄` without the flag).

**Activity** is the bottleneck device's power headroom. For the GPU (NVML) and
the CPU (zenergy socket energy), `(watts − idle) / (nominal_frac × limit −
idle)`; the larger wins. 100 is sustained heavy load, spikes reach 125. Idle
floors are learned from 10 s means and never rise. Without power sensors it
falls back to utilisation.

**kraken-lcd** ("V3b Plasma Blackbody" face)

- A 270° activity gauge, 0–125, with a 100–125 redline where spikes glow
  blackbody-hot and a pegged gauge throws smoke and embers.
- An inner dial of 24 bars with 30 minutes of activity history and a time
  scale; a tokens·24h chart; model name and tuning line; coolant, CPU and GPU
  temperatures; CPU and memory.
- **LCD tokens chart.** Under the temperatures the LCD (layout A1) plots
  decoded tok/s over 24 hours, newest on the left, scaled to a 1·2·5 ceiling
  printed top left. The current generation rate floats large over the
  chart's far end, with `tok/s` above it (#55): a 5 s moving average of the
  decoded-token counter, `7.5` under 10, `112` up to 999, then `1.2k` and
  `12k`. It reads `0` (grey) once no token has been decoded for 3 s, as
  during prompt processing or when idle, and `—` with no counter or no data. In `upload.mode = "change"` it
  moves in its printed steps with a 30 % margin, so the panel re-uploads
  only when the text changes; stream mode shows it every frame.
- Distinct "AI down", "no model" and "no data" states. After 30 s without data
  the LCD returns to the stock coolant screen.
- *Change* mode (default: upload only when a drawn value changes, at most once
  per `min_interval_s`) or opt-in *stream* mode (10 fps, animated gauge).

**External frame overlay (opt-in)**

- `llama-screen` and `kraken-lcd` can present a fresh external `LBFR0001` raw
  frame when one is written under `/run/llama-bored-overlay`. The 1080p frame is
  `screen.rgb` (1920x1080 RGB24) and the LCD frame is `kraken.rgb` (320x320
  RGB24, circular mask applied by `kraken-lcd`). Both are disabled by default
  (`overlay_enabled = false` for `llama-screen`, `[overlay] enabled = false` for
  `kraken-lcd`). A missing, stale (default 5 s), future-skewed, wrong-sized or
  refused file falls back to the built-in dashboard or dial. Readers require a
  regular, non-world-writable file at the exact size and never follow symlinks.
- The 1080p overlay replaces the DRM output and the published `frame.rgb`; set
  `overlay_enabled = true` (and optionally `overlay_frame_path` and
  `overlay_stale_after_s`, 0.5..=60.0) in `screen.toml`. The LCD overlay uses
  the compile-time path `/run/llama-bored-overlay/kraken.rgb` and `[overlay]`
  in `config.toml`. Both units get read-only access via group `llama-overlay`.

**llama-light** (ASUS Aura USB RGB, Corsair STRAFE RGB MK.2 keyboard)

- Maps any snapshot metric (activity, gpu, cpu, cpu_topk (the busiest
  cores), load, mem, tokens_rate, coolant, gpu_temp, cpu_temp) to colour,
  with `[[light]]` layers: solid, ring, bar, pulse or heat styles, palettes or your own colour stops, smoothing,
  brightness caps and an idle colour.
- Fans on a splitter (mirrored) or a daisy chain (per-fan values).
- Per-key keyboard gauges: bars two key rows tall, a tokens/s dial on the
  number pad, with an optional tweened frame pipeline so values glide
  instead of flicker. The example file has a full layout. On stop the
  keyboard gets its own lighting back.

  <img src="docs/media/keyboard.gif" alt="The keyboard layout during the same 15 seconds: activity on the F-row, GPU and busiest cores as two-row bars, GPU temperature on the navigation keys, tokens/s as a dial on the number pad">

  <sub>The keyboard layout during the same 15 seconds, computed by llama-light
  from the recorded snapshots and drawn with simulated keycap bleed.</sub>
- Live reload: edits to `light.toml` apply within 2 s; a bad file is logged
  and ignored.

**llama-metrics** (Prometheus)

- `GET /metrics` on `:19477` for a CIDR allowlist. Numbers and model names
  only; never prompt or output text. Every snapshot field is exported (a
  test fails if one is not).
- It is the one scrape target: never scrape the engines through
  llama-swap's `/upstream/<id>/…`, which can load a model (#70).
- Since 0.5 (#71) every engine's numbers that mean the same thing are one
  series, told apart by labels: `model` (the llama-swap model id, exact;
  the join key), `engine` (`llamacpp`, `vllm`, `sglang`, `strata`,
  `tqllm` or `openai`), and `slot`, `state`, `status` and `reason` where they apply.
- Names carry their unit, ratios are 0 to 1, only counters end in
  `_total`, and descriptive strings live on `llamabored_model_info` only.
  Counters count since llama-watch started: an engine restart or a model
  unloading and coming back carries on from the total, and only a
  llama-watch restart resets them (which `rate()` handles). A series an
  engine cannot report is absent, not zero; a model that is not loaded has
  no series at all, while the host series stay.

Per model (labels `model`, `engine`):

| Series | Type | Filled by |
|---|---|---|
| `llamabored_model_info{display_name, quant, kv_type, version}` | gauge, 1 | every engine (`version`: Strata, tqLLM's `engine.build`; empty when unknown) |
| `llamabored_model_state{state}` | gauge | every engine (`ready`, `starting`, `stopping`, `other`) |
| `llamabored_model_context_size_tokens` | gauge | `-c`, `--max-model-len`, `--context-length`, Strata `context`, tqLLM `engine.context_per_slot` (else `--context` / `--np`) |
| `llamabored_model_requests_running`, `…_requests_waiting` | gauge | llama.cpp (`requests_processing`, `requests_deferred`), vLLM, SGLang, Strata, tqLLM (its requests by phase) |
| `llamabored_model_inflight_requests` | gauge | every engine, from llama-swap's `/api/events` while a vLLM or SGLang model is loaded (#80); one aggregate per model, never a series per request |
| `llamabored_model_slots` | gauge | llama.cpp slots; vLLM `--max-num-seqs`, SGLang `--max-running-requests`, Strata 1, or its `batch_slots` in parallel mode (#81), tqLLM `engine.slots` (else `--np`) |
| `llamabored_model_kv_cache_usage_ratio` | gauge | KV in use / capacity (#79), else the engine's own ratio: every engine but tqLLM and OpenAI-compatible |
| `llamabored_model_kv_used_tokens`, `…_kv_capacity_tokens` | gauge | KV across all sessions (#79): llama.cpp (`/slots`), vLLM (ratio × `kv_cache_size_tokens`, block-rounded), SGLang, Strata |
| `llamabored_model_kv_cached_tokens` | gauge | SGLang's reusable radix cache, not part of used (#79) |
| `llamabored_model_kv_sessions` | gauge | slots holding tokens (llama.cpp, Strata), else running requests (#79) |
| `llamabored_model_kv_unified` | gauge | llama.cpp: 1 when every slot shares one pool (#79) |
| `llamabored_model_prompt_tokens_total` | counter | every engine (llama.cpp and OpenAI-compatible from llama-swap's activity rows) |
| `llamabored_model_prompt_cached_tokens_total` | counter | llama.cpp (`cache_tokens`), vLLM, SGLang, Strata (`reused`), tqLLM (`prefill_cached_tokens`) |
| `llamabored_model_generation_tokens_total` | counter | every engine (llama.cpp `tokens_predicted_total`; OpenAI-compatible from activity rows) |
| `llamabored_model_prefill_seconds_total`, `…_decode_seconds_total` | counter | llama.cpp (`prompt_seconds_total`, `tokens_predicted_seconds_total`), vLLM (per-request time sums), Strata (`prompt_ms`, `decode_ms`), tqLLM (completed requests' `prefill_ms`, `decode_ms`) |
| `llamabored_model_requests_total{status}` | counter | every engine, from llama-swap's activity rows (`ok` is 2xx, else `error`) |
| `llamabored_model_time_to_first_token_seconds` | summary (`_sum`, `_count`) | vLLM, SGLang |
| `llamabored_model_inter_token_latency_seconds` | summary | vLLM, SGLang |
| `llamabored_model_request_duration_seconds` | summary | vLLM, SGLang (e2e histograms); others from activity row durations |
| `llamabored_model_spec_draft_tokens_total`, `…_spec_accepted_tokens_total` | counter | vLLM, Strata, tqLLM (`drafted`, `accepted`), llama.cpp (activity draft fields) |
| `llamabored_model_spec_drafts_total` | counter | vLLM, Strata (`strata_telemetry.v1` `totals.draft_rounds`; legacy Strata and other engines count no draft rounds) |
| `llamabored_model_preemptions_total`, `llamabored_model_sleeping` | counter, gauge | vLLM |
| `llamabored_model_kv_block_size_tokens`, `llamabored_model_prefix_caching` | gauge | vLLM `cache_config_info` |
| `llamabored_model_expert_cache_hit_ratio`, `…_pcie_share_ratio` | gauge | Strata: `moe.vram_hit_pct` (`strata_telemetry.v1`) else the newest finished request's `hit_rate`, and `pcie_share` |
| `llamabored_slot_context_used_tokens` | gauge | llama.cpp; labels `model`, `engine`, `slot` |
| `llamabored_slot_context_resets_total{reason}` | counter | llama.cpp; labels `model`, `engine`, `slot`; best-guess reason (compacted, new, evicted, unknown) |

The latencies are `summary` families with no quantiles: one `# TYPE …
summary` and a `_sum` and `_count` sample per model, both counters to
`rate()`. Not reported, so absent: TTFT and ITL for llama.cpp, Strata,
tqLLM and OpenAI-compatible servers; prefill and decode seconds for SGLang and
OpenAI-compatible servers; speculative counters for SGLang (it reports
only gauges) and OpenAI-compatible servers. SGLang's request counter
(the `is_streaming="false"` series as well as the sum), prompt,
generation and cached counters, its end-to-end and
time-to-first-token histograms, and its queue-time histogram are still
read to fill one RECENT row when one streaming request was alone,
that finish was the only one within a few seconds of the row, and
the row matches its prompt, output, duration and end time. A non-streaming
request contributes its cached count only. Without an `is_streaming`
label on the first-token series, only the cached count is filled. The
prompt rate is shown only while the engine's queue count and request
count agree at an idle point, so on an engine whose queue count runs
ahead of its request count it stays `--`. None of these fill the
prefill or decode seconds.

Host and exporter:

| Series | Labels | Meaning |
|---|---|---|
| `llamabored_activity_ratio` | | Activity, 0 to 1.25 (1 is nominal sustained load) |
| `llamabored_load_ratio`, `_cpu_utilization_ratio`, `_cpu_topk_utilization_ratio`, `_gpu_utilization_ratio` | | Host load, 0 to 1 |
| `llamabored_coolant_celsius`, `_cpu_celsius`, `_gpu_celsius` | | Temperatures |
| `llamabored_gpu_power_watts`, `_gpu_power_limit_watts`, `_cpu_power_watts` | | Power draw and GPU limit |
| `llamabored_gpu_memory_used_bytes`, `_total_bytes`; `llamabored_memory_used_bytes`, `_total_bytes` | | VRAM and system memory |
| `llamabored_ai_state` | `state` | down / idle / loaded |
| `llamabored_temperature_celsius` | `chip`, `sensor` | Every temperature TEMPS shows, the GPU as `chip="gpu"` (#74); the coolant, CPU and GPU series stay |
| `llamabored_fan_rpm`, `llamabored_fan_pwm_ratio` | `chip`, `channel`, `label` | FANS panel, when `[fans]` is on (read only) |
| `llamabored_source_up`, `llamabored_source_latency_seconds` | `source` | Health of each watcher source (llama-swap, running, slots, metrics, activity, gpu, hwmon, proc) |
| `llamabored_collector_suspected_loads_total` | `model` | Suspected model loads after an upstream read (#70); absent while there are none |
| `llamabored_snapshot_up`, `_snapshot_stale`, `_snapshot_age_seconds`, `_snapshot_seq` | | Snapshot freshness |
| `llamabored_exporter_build_info`, `_exporter_rejected_connections_total` | | Exporter version and refusals |

Examples:

```promql
# Decode tok/s while generating, per model
rate(llamabored_model_generation_tokens_total[5m])
  / rate(llamabored_model_decode_seconds_total[5m])

# Prompt cache hit ratio
rate(llamabored_model_prompt_cached_tokens_total[5m])
  / rate(llamabored_model_prompt_tokens_total[5m])

# Speculative acceptance
rate(llamabored_model_spec_accepted_tokens_total[5m])
  / rate(llamabored_model_spec_draft_tokens_total[5m])

# KV cache headroom, tokens (#79)
llamabored_model_kv_capacity_tokens - llamabored_model_kv_used_tokens

# Mean time to first token, seconds
rate(llamabored_model_time_to_first_token_seconds_sum[5m])
  / rate(llamabored_model_time_to_first_token_seconds_count[5m])
```

Prefill tok/s is `rate(prompt_tokens_total - prompt_cached_tokens_total)`
over `rate(prefill_seconds_total)` (every engine times only the tokens it
computed). Add a display name with `* on (model, engine)
group_left(display_name) llamabored_model_info`.

**Dashboards need a migration for 0.5**: every per-model series changed
its labels (`model` and `engine` instead of `name` and `full_name`) and
many changed names. [CHANGELOG.md](CHANGELOG.md) has the old-to-new table.

**Backends behind llama-swap.** llama-bored tells each model's server apart
by its launch command (or `[llama.backends]` in `watch.toml`):

| Backend | What you get |
|---|---|
| llama.cpp `llama-server` and forks (ik_llama.cpp, PrismML) | Everything: tok/s, SLOTS with context fill and reset reasons, live IN/OUT text (needs `LLAMA_SERVER_SLOTS_DEBUG=1` on current llama-server; without it IN/OUT show the last finished exchange from llama-swap captures, #66), the tuning line |
| SGLang | tok/s, running and queued requests, KV fill and cache hit rate from `sglang:*` metrics (start it with `--enable-metrics`); tuning line from its flags; IN/OUT from llama-swap captures |
| vLLM | The same from `vllm:*` metrics, plus speculative-decoding acceptance (`spec 78 %`, also on the LCD), mean TTFT, inter-token and request latency, preemptions, and the KV dtype, block size and prefix caching from `cache_config_info`; IN/OUT from llama-swap captures |
| Strata (`serve/server.py --engine strata`, or recognised by its JSON `/metrics`) | From its JSON `/metrics`: tok/s, running and queued requests (one at a time, or `active_batch_size` / parallel slots), its settings in SETUP (context, KV, expert cache, spec depth, serving knobs), speculative acceptance (and `totals.draft_rounds` on `strata_telemetry.v1`), window prefill and decode tok/s, KV utilization and recent prefix cache hit rate (`kv.utilization_pct`, `kv.prefix_hit_pct`, `kv.used_tokens`/`total_tokens` on `strata_telemetry.v1`, falling back to slot estimation on legacy payloads), expert cache hit rate (`moe.vram_hit_pct` or newest request `hit_rate`) and PCIe share, and its live phase (`writing a tool call: write`, tty11 only, never exported); numbers and short tokens only, at most 1 MiB, `history` never read; IN/OUT from llama-swap captures. Started with `--api-key`, it falls back to llama-swap's request log (llama-bored keeps no keys) |
| tqLLM (`tqserve`, `--entrypoint tqserve`, a `tqllm…` image, or recognised by its monitor snapshot, #180) | From `/api/monitor/v1/snapshot`: tok/s as the running requests' own rates, running and queued requests and the slot count, prompt, cached, output and speculative counters per request, window prefill and decode tok/s, an in-flight RECENT row per request, SLOTS lines with each request's context; `fit` from `/health` in SETUP; no KV gauge and no `/slots`; IN/OUT from llama-swap captures. See **tqLLM** below |
| Any other OpenAI-compatible server (TabbyAPI, ...) | Token counts from llama-swap's request log; GPU, CPU and activity as always |

When the launch command does not name the server (a container whose image
starts it, or a wrapper script), llama-watch reads that model's `/metrics`
once while it is loaded and recognises the server by its metric names
(`vllm:`, `sglang:`, `llamacpp:`), or Strata by the shape of its JSON (an
object whose `engine` and `live` members are objects); when `/metrics` says
nothing, one tqLLM monitor snapshot read tells tqLLM (#180, below). It only ever reads models llama-swap
reports as `ready`, so it never makes llama-swap load one (see
**Never swaps models** below).
`[llama.backends]` overrides the detection. Once the server is known either
way, its flags are read from the arguments after the image of a
`podman run` / `docker run` command (the whole command when no image is
found), so a llama.cpp image started by digest still gets its ctx, KV,
`-ncmoe` and quant in SETUP and on the exporter (#67).

IN and OUT show a llama.cpp model's live prompt and output from `/slots`.
Current llama-server sends that text only when it runs with
`LLAMA_SERVER_SLOTS_DEBUG=1`; an env var set on llama-swap does not reach a
server in its own container, so pass it there with `-e`. Without it IN and
OUT show the last finished exchange from llama-swap's request captures and
the log says so once per model; SLOTS, ctx and resets still come from
`/slots`, and a server restarted with the variable gets live text again.

**tqLLM** (#180). A launch command that names no server, and whose
`/metrics` gives no known names, gets one more probe that load: `GET
/upstream/<id>/api/monitor/v1/snapshot`. A snapshot makes it tqLLM; the
log says so once (`<id>: launch command names no server; no known metric
names; /api/monitor/v1/snapshot says tqllm`), and once if not (`…; no
tqLLM snapshot (http status); staying openai`). A tqLLM model's snapshot
is read at the metrics cadence in place of `/metrics`, through the same
fresh gate: at most 256 KiB, nested at most 8 deep, no redirects, its
`schema_version` exactly 1 and the fields llama-watch uses checked
strictly (unknown members are ignored). Another schema is no metrics: the
model is counted from llama-swap's activity rows, and the log says once
per load `<id>: tqLLM snapshot schema_version 2 is not 1; using llama-swap
activity`. Its `hardware` block, `engine.host`, `engine.device_id` and
`engine.model` are never read. `/health` is read once per load and once
per `instance_id`, for its `fit`; a non-2xx answer there loses only the
`fit` (logged once, `<id>: no tqLLM /health (http status); no fit
shown`), and the model's gauges stay. tqLLM writes control characters raw
inside `fit`, which JSON forbids, so each is read as a space. Token
counts, times and rates above 2^53 − 1 make the snapshot malformed. The
slot admin (`POST /admin/slots`)
and the chat bridge are never called; llama-watch sends tqLLM only GETs.

- **Counters** come from the requests the snapshot lists: each request's
  prompt, cached and output tokens and its drafted and accepted tokens
  count once per `instance_id`, as they grow and when it completes. A
  failed or cancelled request adds nothing more. A new `instance_id` is a
  restart: its counters start again (logged once). tqLLM keeps its last
  32 finished requests; a request id that left that list before
  llama-watch saw it finish is a gap, logged once, its unseen tokens not
  counted.
- **Gauges**: running is the requests in `prefill` or `decode`, queued
  those `queued`, the request cap `engine.slots`. tqLLM has no KV gauge
  and no `/slots`. GEN and PROMPT are the sums of the running requests'
  own `decode_tokens_per_second` and `prefill_tokens_per_second` (0 with
  none in that phase, `--` while none has a rate yet). The backend line
  ends with the spec acceptance and the engine speeds of the window, from
  the completed requests' `prefill_ms` and `decode_ms` (the prefill
  tokens beyond the cache; every output token after the first).
- **In flight**: each queued, prefill or decode request is a RECENT row.
  `pp` fills toward the prompt from `prefill_processed_tokens`, with
  `prefill_cached_tokens` as the cached part; `gen` counts its output; DUR
  is tqLLM's `elapsed_ms`; PROMPT and GEN are that request's own rates.
  A queued request shows `--` until its prompt is known. The running
  requests come first; at most four queued ones follow, the next to run
  first, and a queued one never pushes a running one out of the 16 rows
  RECENT tracks. llama-swap's finished rows take the flights over one
  each, oldest first, an exact prompt match first; a request tqLLM still
  lists as running takes no row, even one with its prompt.
- **Finished rows**: tqLLM sends llama.cpp-style `timings` without a
  cached count, so llama-swap's `input_tokens` is the whole prompt and
  CACHED is `--`. When exactly one completed request in the snapshot has
  the row's prompt and output counts and ended within 2 s of the row,
  CACHED takes that request's `prefill_cached_tokens`, a generation rate
  llama-swap left out takes that request's own, and PROMPT is that
  request's `prefill_tokens_per_second`. That is the one exception to "a
  value llama-swap reported is never replaced": llama-swap's prompt rate
  for tqLLM is the whole prompt, cached part included, over the prefill
  time (6,000 tokens with 5,000 cached, read in 1 s, give 6,000/s), while
  the in-flight row showed the uncached 1,000/s. Two candidates, or none,
  fill nothing, and the row keeps llama-swap's numbers. A request seen
  only as finished on the first read is counted but fills no row: when it
  ended is not known, and it may predate llama-watch. When llama-swap's
  row ids start again (#44), the fills go.
- **SLOTS** gets `engine.slots` lines (at most 64): each running request
  keeps the line it took (the lowest free one when it started), its
  prompt progress (`1,024/6,000` beyond the cache while it reads) and
  what it generated, and its `context_tokens` on the ctx meter against
  `engine.context_per_slot`; a free line is idle.

```text
  SLOTS  prompt processed                        decoded                                  ctx · 6h
  s0 gen ▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄             288/800   150 tok      ctx ▄···········   950/32k
  s1 gen ▄▄▄▄▄▄···········         1,024/6,000   0 tok        ctx ▄▄··········    6k/32k
  tqllm  running 2/2 · queued 1 · spec 66 % · prefill 310/s · decode 84.2/s

  RECENT TIME      MODEL       IN   CACHED   OUT  PROMPT     GEN    DUR
>        18:47:20  moe-tq   6,000    1,024     0  ~1,138      --   0.9s ▇▄▄▇▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁ pp
>        18:47:18  moe-tq     800      512   150    ~443   ~83.5   2.5s ▆▂▇▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁ gen
```

A llama-swap entry for tqLLM in podman (invented paths and image).
tqserve listens on its default port 8086 inside the container, on all of
the container's interfaces, and podman publishes it on the host's
127.0.0.1 only, at llama-swap's `${PORT}`. The weights are mounted
read-only. The first start of a model can take many minutes while tqLLM
prepares it and its memory fit measures, so `healthCheckTimeout` (in
seconds, llama-swap's default is 120) must allow for that, or llama-swap
gives up on the start:

```yaml
healthCheckTimeout: 1800
models:
  moe-tq:
    name: "MoE TQ"
    proxy: "http://127.0.0.1:${PORT}"
    cmd: >
      podman run --rm --name moe-tq --device nvidia.com/gpu=all
      -p 127.0.0.1:${PORT}:8086
      -v /models/moe-tq:/models:ro
      --entrypoint tqserve ghcr.io/example/tqllm:latest
      --model /models/moe-tq.gguf -md /models/moe-tq-drafter.gguf
      --context 65536 --np 2 --kv bf16 --draft-max 4
      --host 0.0.0.0 --port 8086
    cmdStop: podman stop moe-tq
```

Its flags fill SETUP (#180): `--context` (split across `--np` slots),
`--np`, `--kv`/`-ctk`/`-ctv` (`bf16` when none is given, drawn grey;
one side named makes the other `bf16`; a value that is not a token leaves
the KV unknown), `--mtp` or `-md`
(DFlash2), `--draft-max`, `--reasoning`, `--reasoning-budget`,
`--temperature`, `--top-p`, `--top-k`, `--moe-host-mb` and
`--moe-cache-mb`; no path is kept, and a later value that does not parse
is ignored. Once read, the snapshot's `engine.context_per_slot` and
`engine.slots` replace the flags' values.

**Never swaps models (#70).** llama-swap starts, or swaps in, any model
an `/upstream/<model>/…` request names that is not loaded, so llama-watch
makes sure its own polling never does:

- **Fresh gate.** Every upstream read (`/metrics`, `/slots`, the one-time
  engine probe, SGLang's `/v1/loads?include=core` for an in-flight row,
  tqLLM's `/api/monitor/v1/snapshot` and `/health`, #180)
  is sent right after a `/running` read of its own, and only
  for a model that read lists as `ready`. A model that was ready a moment
  ago but is not in that read is skipped, not retried.
- **No reads during a swap.** If that `/running` lists any model as
  `starting`, `stopping` or in any other state, no upstream request is
  made for the rest of that round.
- **Self-check.** `/running` is read again just after each upstream read.
  A model `starting` there, or an upstream read slower than 2 s, is a
  suspected load: a warning names the model and path
  (`<id>: suspected model load after GET /upstream/<id>/metrics (…)`), that
  model gets no upstream reads for 5 minutes, and
  `llamabored_collector_suspected_loads_total{model}` counts it.
- A `409`, or any other non-2xx answer, from an upstream read means "not
  available now": that model's engine series are dropped as on unload,
  it is not read again that round, and llama-swap's `source_up` stays 1.
  A 409 is logged once (`<id>: llama-swap says not loaded; skipping until
  ready`). Redirects are never followed. (A non-2xx to `/v1/loads` only
  says that SGLang lacks it: it is not asked again for that load, and the
  model's gauges stay.)
- llama-swap's own `/api/events` stream (#80), read while a vLLM or
  SGLang model is loaded, names no model path and cannot load one, like
  `/running`.

When a model is not running, its series are simply absent: llama-metrics
renders only what the snapshot holds, so the exposition stays valid and
`llamabored_ai_state` is still there.

llama-swap still decides between our `/running` read and our upstream
read, so a short window remains (one request apart, normally well under
a millisecond) in which another client's request can start a swap. As optional extra protection, list the
poller's paths in llama-swap's `upstream.ignorePaths` (v256 and later):
llama-swap then answers such a request for a model that is not loaded
with `409` and never loads it. Listing `ignorePaths` replaces llama-swap's
default pattern, so keep that one too:

```yaml
upstream:
  ignorePaths:
    - '.*\.(js|json|css|png|gif|jpg|jpeg|ico|txt)$'
    - '^/(metrics|slots|props|health)$'
    - '^/api/monitor/v1/snapshot$'
```

**Works without AI:** llama-swap, NVIDIA, the power sensors and the Aura
controller are optional; missing sources show "—".

## Supported hardware

| Device | USB id | Status |
|---|---|---|
| NZXT Kraken **Z53** | `1e71:3008` | **Tested** (kraken-lcd) |
| NZXT Kraken Z63 / Z73 | `1e71:3008` (same id) | Same LCD protocol, accepted, **untested** |
| Other NZXT (Kraken 2023/Elite, X-series) | other ids | Not supported; kraken-lcd refuses them |
| ASUS Aura USB mainboard controller | `0b05:18f3` | **Tested** (llama-light, addressable header 1) |
| Corsair STRAFE RGB MK.2 | `1b1c:1b48` | **Tested** (llama-light, per key, lighting interface only) |
| Other Corsair keyboards | other ids | Not supported |

The Z63 and Z73 report the same USB id and `z53` hwmon name as the Z53, so no
software check can tell them apart. If you try one, read
[docs/SAFETY.md](docs/SAFETY.md) first and stay close for the first run.

## Requirements

- Linux with **systemd**.
- For the LCD (optional): one NZXT Kraken Z and the **`nzxt-kraken3`** hwmon
  driver (mainline since 6.9) bound to it. With none attached the installer
  skips kraken-lcd's unit, udev rules and state directory (the binary is
  still installed) and says how to add it later: attach the cooler and run
  the installer again. With more than one it refuses.
- **Rust** via rustup (`rust-toolchain.toml` pins the version), plus
  `cargo-deny` and `cargo-audit` for `scripts/check.sh`.
- For the build and install scripts: `git`, a C compiler as the linker
  (`cc`), `nm` (binutils), `ldd` (glibc), `sha256sum` (coreutils),
  `setfacl`/`getfacl` (acl), and udev and `systemd-sysusers`. `python3` is
  optional (the font rebuild check is skipped without it).
- Optional: an **NVIDIA** GPU and driver (NVML); **llama-swap** on loopback
  (`llama-server --metrics` for token rates, `LLAMA_SERVER_SLOTS_DEBUG=1` for
  live text); **zenergy** (AMD socket power); **k10temp** or **coretemp**; a
  **Super-I/O hwmon** (`nct67xx`, `it87`, ...) for FANS.

## Safety model

The Kraken's USB device drives the LCD **and** the CPU pump and fans; the Aura
controller also runs fan-header lighting. The design treats cooling as the
main risk:

- **Closed command sets.** kraken-lcd can build nine LCD commands; pump, fan,
  init, brightness and firmware commands do not exist in the code.
  llama-light can build two Aura opcodes (set direct mode, stream colours) and
  four keyboard report shapes, with no save-to-flash, profile or firmware
  writes. Tests check all three tables.
- **Cooling guard and HALTED latch.** Every LCD operation is bracketed by
  read-only checks of the cooler's hwmon (pump mode, pump rpm against the
  firmware's own pump duty, USB device, bootloader). Any change stops all device I/O and writes a latch file.
  A pump-speed latch clears itself after 10 minutes of normal pump operation
  (at most 3 times a day); any other latch stays until an explicit root
  command clears it.
- **Nothing writes sysfs.** The FANS panel only reads.
- **Split privileges.** One reader with no device access; writers with no
  network and only their own device nodes. kraken-lcd's hidraw grant is
  pinned by udev and `DeviceAllow=` to the cooler's node; its usbfs grant is
  class-wide in the unit, and udev gives only the cooler's usbfs node to its
  group. llama-light is pinned the same way to two hidraw nodes, the Aura
  controller and the keyboard's lighting interface. One exporter that opens
  no device. Only llama-metrics and llama-cast listen, both off by default.
- **Stock restore on stop.** Stopping or crashing kraken-lcd gives the screen
  back to the stock readout; llama-light leaves a neutral colour in RAM and
  hands the keyboard back to its own lighting.

Details: [docs/SAFETY.md](docs/SAFETY.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Install (the lazy way)

Point your AI agent (with root, and you nearby) at
[`skills/install/SKILL.md`](skills/install/SKILL.md): *Install llama-bored on
this machine following skills/install/SKILL.md*. It checks the machine, builds
and verifies as your normal user, writes the configs from what it detects
(asking you about text panels, fans, RGB, the exporter and stream mode),
installs, and does a guarded first LCD write. It has hard rules against
touching cooling.

## Manual install

As your normal user; `sudo` only where shown.

```sh
git clone https://github.com/alexderz/llama-bored && cd llama-bored
git fetch origin && git switch --detach origin/main
scripts/check.sh                  # fmt, clippy, tests, deny, audit, safety fences, release build
scripts/cooling-snapshot.sh | tee ~/cooling-before.txt
sudo install -d -o root -g root -m 0755 /usr/local/src
sudo cp -a --no-preserve=ownership "$PWD" /usr/local/src/llama-bored
sudo chmod -R go-w /usr/local/src/llama-bored
sudo setfacl -R -b /usr/local/src/llama-bored
sudo /usr/local/src/llama-bored/scripts/install.sh   # add --enable-light to enable RGB for boot; save the rollback text
```

`install.sh` installs only a build that `check.sh` produced from a **clean
tree whose HEAD is an ancestor of the published `origin/main` tip**. That
tip is read with `ls-remote` and must equal `refs/remotes/origin/main`.
When `/etc/llama-bored/allowed_signers` exists, the tip's SSH commit
signature must verify; a symlink there is refused, and the file and its
parent must be root-owned and not group- or world-writable. Run it from the
root-owned copy above, not from the user clone. That copy, its ancestors,
the `target/` directory, `target/check-provenance.txt`, and the files
inside `scripts/`, `packaging/`, `target/release/`, and `.git/` must be
root-owned, not symlinks, and not group- or world-writable. `.git` must
be a real directory. A named-user or named-group POSIX write ACL is
refused. On a root-owned sticky `TMPDIR` leaf, mirrored `group::` and
`other::` lines are allowed. `TMPDIR` (or `/tmp`) must be root-owned; the
leaf may be group-writable only with the sticky bit.
Binary hashes must match. A local `refs/heads/main` by itself is not the
anchor. The review ignores the installing user's gitconfig and refuses
`refs/replace`, a gitfile, `commondir`, grafts, alternates,
`.git/config.worktree`, `[include]` or `[includeIf]`, or a repo
`sshCommand`, `insteadOf`, `worktree`, or `worktreeConfig`.
This does not protect
against a fully compromised root, or a compromised origin that holds a
trusted signing key. Root never runs git or cargo. It creates the
users and udev rules, creates `/var/lib/kraken-lcd`, enables `llama-watch`,
and **never starts kraken-lcd**. llama-light is enabled only with
`--enable-light`; llama-metrics is never enabled. A file it replaces with different content is kept as
`<file>.bak-<previous sha>`; an unchanged file gets no backup, and it keeps
only the newest three of its own backups per file. Backups you name yourself
(`watch.toml.bak-pre-setup`) are left alone. Then, as root:

```sh
systemctl start llama-watch                           # tty11: Ctrl+Alt+F11
d=$(mktemp -d) && chmod 0755 "$d" && install -m 0644 fixtures/views/test-card.json "$d/"
runuser -u kraken-lcd -- /usr/local/libexec/llama-bored/kraken-lcd show-image --view "$d/test-card.json"
```

The LCD shows a "TEST IMAGE" card. Run `scripts/cooling-snapshot.sh` and
compare: `pwm1_enable`/`pwm2_enable` unchanged, pump rpm about the same. Then:

```sh
sudo systemctl enable --now kraken-lcd
sudo systemctl start llama-light                         # optional RGB; enable to keep it
sudo usermod -aG llama-view "$USER"                      # optional, for llama-view; log in again
```

Installed: binaries in `/usr/local/libexec/llama-bored/` and
`/usr/local/bin/llama-view`, the font in `/usr/local/share/llama-bored/`,
configs in `/etc/llama-bored/`, units in `/etc/systemd/system/`, udev rules
`71-kraken-lcd`, `72-llama-view`, `93-kraken-lcd-hidraw` and
`94-llama-light-hidraw` in `/etc/udev/rules.d/`,
users from `/etc/sysusers.d/llama-bored.conf`. Stable device links:
`/dev/kraken-lcd/hid`, `/dev/llama-light/aura` and
`/dev/llama-light/keyboard`.

## Configuration

Four files in `/etc/llama-bored/`, one per service. The installer copies each
example from `packaging/` only if the file does not exist, and never
overwrites your edits. Every key has a default and a range (see the comments
in the examples), except `listen` and `allow` in `metrics.toml`, which are
required. Check a file without starting anything:

```sh
/usr/local/libexec/llama-bored/llama-light check --config /etc/llama-bored/light.toml
/usr/local/libexec/llama-bored/llama-metrics check --config /etc/llama-bored/metrics.toml
```

**`watch.toml`** (llama-watch):

| Key | Meaning |
|---|---|
| `[llama] enabled`, `url` | Poll llama-swap at a **loopback** URL (default `http://127.0.0.1:8080`). Point it at llama-swap itself, not a proxy in front of it |
| `[llama.backends]` | `"model-id" = "llamacpp"`, `"sglang"`, `"vllm"`, `"strata"`, `"tqllm"` or `"openai"`: overrides the backend detected from the launch command |
| `[models.aliases]` | `"long-model-id" = "Short Name"` |
| `[load] cpu_limit_w`, `nominal_frac` | CPU full-load socket watts; `nominal_frac` (0.8) of each limit reads 100 |
| `[load] idle`, `gpu_idle_w`, `cpu_idle_w` | `"auto"` learns idle floors; `"fixed"` uses the watts as given |
| `[tty] blank_min`, `sleep_min` | Burn-in guard for the tty11 monitor: blank after N min without a keypress, power down at M (0 = off) |
| `[tty] show_text`, `prompt_view` | Show the live prompt/output (`true`) and strip chat templates (`"clean"`) or not (`"raw"`) |
| `[tty] gen_ceiling_tps`, `prompt_ceiling_tps` | Tops of the tok/s scales (250, 1500) |
| `[tty] palette` | `"llama"` (default): load llama-bored's 16 heat colours on tty11; `"vga"`: the kernel's colours |
| `[tty] font`, `size` | `"12x24"` (default) or `"12x22"`; `size = "COLSxROWS"` (160x26 to 1024x512) sizes tty11 at start. See below |
| `[tty] chart_glyphs`, `ctx_history_h` | `"eighths"` (bundled font) or `"halves"`; SLOTS history hours (1–24) |
| `[fans] enabled`, `hwmon`, `channels`, `labels` | Off by default. `hwmon` is a **name** from `cat /sys/class/hwmon/*/name` |

**`config.toml`** (kraken-lcd):

| Key | Meaning |
|---|---|
| `[upload] mode`, `stream_fps` | `"change"` (default) or `"stream"` (1–12 fps, 10 by default) |
| `[upload] min_interval_s` | Change-mode gap between uploads (floor 10). Re-run `install.sh` after changing it, so `RestartSec` follows |
| `[snapshot] stale_after_s`, `watch_down_stock_after_s` | When "no data" starts (1 s) and when the stock screen returns (30 s) |
| `[display] variant`, `rotate_deg` | `a1` (with tokens·24h) or `a3` (dial-first); 0/90/180/270 |
| `[overlay] enabled`, `stale_after_s` | Opt-in external 320x320 frame from `/run/llama-bored-overlay/kraken.rgb`; off by default, 5 s freshness |

**`light.toml`** (llama-light):

```toml
[aura]
enabled = true
leds_per_fan = 6          # 1..=20
fans = "mirrored"         # "mirrored" (splitter) or "chain" (daisy chain)
# chain_len = 4           # fans = "chain" only, 1..=120; at most 120 LEDs in all
brightness_max = 80       # cap on every LED, 0..=100 %
fps = 10

[keyboard]
enabled = false           # Corsair STRAFE RGB MK.2, per key
brightness_max = 100

[[light]]                 # later entries draw over earlier ones
target = "aura.fans"      # or "aura.chain[2]", 'keyboard.keys["F1".."F12"]', "led:110"
metric = "activity"       # gpu, cpu, cpu_topk, load, mem, tokens_rate, coolant, gpu_temp, cpu_temp
range = [0, 100]
style = "solid"           # solid | ring | bar | pulse | ladder | gate | peak | heat
palette = "act"           # act | thermal | mono, or stops = [[0, "#4A55C8"], [100, "#FF3A22"]]
smooth_s = 1.5
idle_color = "#101830"
```

With no `[[light]]` entries every fan shows activity on the LCD's colour ramp.

`packaging/light.example.toml` lists every target: `aura.fans`,
`aura.chain[N]`, `aura.chain[A..B]`, `aura.chain[A..=B]`, `aura.chain[B..A]`,
`aura.chain[B..=A]`, `keyboard.all`, `keyboard.keys["F1".."F12"]`, a key name
such as `"Number Pad +"`, and `led:N`. `aura.chain[4..2]` is fans 2 and 3 from
the far end, the last LED of fan 3 back to the first LED of fan 2, so two
strips mounted end to end grow toward the point where they meet.
A chain (`fans = "chain"`) takes up to 120 fans and at most 120 LEDs in
all, `chain_len` × `leds_per_fan`, which is as far as the header reaches;
`check` rejects a longer one. Strips whose lengths share no fan size can
use a small `leds_per_fan`: with 4, two 28-LED strips are
`aura.chain[0..7]` and `aura.chain[7..14]`.

`style = "heat"` treats an Aura span as a metal bar. The first LED is a
cold sink at the bottom and the last is the heater; the metric drives the
heater (`attack_s` while it rises, `smooth_s` while it falls), and heat
flows down to the foot in `transit_s` seconds. A burst travels as a warm
band, a steady load fills from the top, and an unknown value feeds the
heater 0 % so the bar cools and keeps drawing. Below `range.min` the idle
colour replaces the bar and `follow`, while the bar keeps stepping; a
missing value cools the bar instead. `follow` paints a second Aura target
in the top LED's colour. A `follow` cannot be combined with a target that
covers every fan.

| key | default | |
|---|---|---|
| `transit_s` | 60 | seconds from the top LED to the foot; above 0, at most 3600 |
| `foot_leds` | 5 | bottom LEDs that conduct into the sink; at least 1 and fewer than the span |
| `conduction_s` | 20000 | diffusion time above the foot, in seconds; at least 1, at most 1000000. Smaller spreads a band |
| `follow` | | an Aura target drawn solid in the top LED's colour; it must share no LED with this entry |

A one-LED span cannot hold a foot, so check rejects it. Two LEDs work
with `foot_leds = 1`. `thresholds`, `edge`, `fill_to` and
`gradient = "position"` are rejected. The keyboard has no heat style.

```toml
[aura]
fans = "chain"
chain_len = 2
leds_per_fan = 14

[[light]]
target = "aura.chain[0]"
metric = "activity"
style = "heat"
attack_s = 0.7
smooth_s = 0.7
follow = "aura.chain[1]"
```

The front strip is the bar: its first LED is the sink and its last is the
heater. The top strip follows that heater LED.

**Mirrored vs chained:** on a splitter every fan receives the same data, so
all fans always show the same thing. Per-fan metrics (`aura.chain[N]`) need
the fans daisy-chained on one data line (fan N is LEDs `N × leds_per_fan` on).
The example file has complete examples for both, and a full keyboard layout
(`keyboard-c`) with `[engine]` tweening, a `[base]` colour and named palettes.

**`metrics.toml`** (llama-metrics):

| Key | Meaning |
|---|---|
| `listen` | Required. `"0.0.0.0:19477"`; `"[::]:19477"` for dual-stack |
| `allow` | Required. CIDR allowlist, checked before a byte is read. Ships as `["127.0.0.1/32"]`. Add the Prometheus host's `/32`, for example `["192.168.1.20/32", "127.0.0.1/32"]` |
| `max_conns`, `stale_after_s` | Concurrent connections (16); snapshot age that counts as stale (5 s) |

Keep `allow` equal to `IPAddressAllow=` in `llama-metrics.service` (the
shipped unit is `127.0.0.1/32`), and the port equal to `SocketBindAllow=`.
The unit is the kernel's copy of the rule. `llama-metrics check` warns when
the unit and its drop-ins disagree with `allow`. `run` does not read the
unit. Use a drop-in (`IPAddressAllow=` on its own line first resets the list).
Enable it and open the port yourself:

```sh
sudo systemctl enable --now llama-metrics
curl -s http://127.0.0.1:19477/metrics | head
sudo firewall-cmd --permanent --zone=internal --add-port=19477/tcp && sudo firewall-cmd --reload
```

Scrape it from Prometheus:

```yaml
scrape_configs:
  - job_name: llamabored
    scrape_interval: 5s
    static_configs:
      - targets: ["ai-box.lan:19477"]
```

After editing `watch.toml` or `config.toml`, restart that service
(`llama-watch` or `kraken-lcd`). `light.toml` reloads by itself.

**tty11 on small or mixed screens.** Every display on a GPU shows the same
console, sized at boot for the largest one, so a smaller screen shows only
tty11's top-left corner. Size tty11 for the smallest screen:

```toml
[tty]
font = "10x18"     # "12x24" (default), "12x22" or "10x18": same glyphs
size = "192x60"    # COLSxROWS, 160x26..=1024x512; unset keeps the boot size
```

Which font suits which screen, at 1920x1080 (#73):

| Font | Console | Suits |
|---|---|---|
| `12x24` | 160x45 | a large screen at a distance |
| `12x22` | 160x49 | a 1080p screen at desk distance; FANS does not fit |
| `10x18` | 192x60 | a 1080p screen viewed up close: eight RECENT rows, and FANS (with TEMPS) beside IN/OUT |

From 190 columns FANS sits right of IN/OUT instead of under it.
`llama-watch.service` applies both before the watcher starts with a root
pre-step, `llama-watch tty-setup`, which runs `setfont` and `stty` from the
validated values (restart the unit after a change). Under 48 rows the
dashboard drops panels to fit: IN/OUT first, then FANS, then the chart
shrinks; it shows `tty too small` only below 160x26.

**TEMPS and FANS** (`watch.toml`, `[temps]` and `[fans]`, #74): TEMPS shows
every temperature the host exposes, found in `/sys/class/hwmon` (read only,
found again every 30 s, read at most once a second) plus the GPU, one row
per device with short labels, values coloured at the chip's own
`tempN_max` / `tempN_crit` when that pair rises (on a board chip only
within 15 °C of the board's limits), else at the defaults of the sensor's
kind: coolant 45 / 50 °C, CPU (Tctl and its dies) 80 / 90, GPU 88 / 92,
NVMe 82 / 85, board and memory 60 / 75, Wi-Fi 70 / 85, disks 50 / 60, NIC,
ACPI and the rest 70 / 90:

```text
TEMPS  warn crit
CPU      Tctl 68 · CCD1 64 · CCD2 62
GPU      71
coolant  40
NVMe0    50
board    sys 51 · cpu 51 · aux0 27 · aux1 72 · aux3 27 · aux4 50
NIC      51
Wi-Fi    39
```

Where it goes: from 190 columns, FANS then TEMPS right of IN/OUT; on a
narrower screen with rows to spare, FANS and TEMPS side by side under
IN/OUT; at 160x49 (12x22 at 1080p) TEMPS shrinks to one line of each row's
hottest value (`TEMPS  CPU 68 · GPU 71 · NVMe0 67 ...`) and FANS hides, so
OUT keeps its three rows. Use the 10x18 font for both panels whole.

Which sensors and fans show, the same way for both:

- `allow`: empty is everything discovered; otherwise only the matches.
- `block`: always hidden, whatever `allow` says.
- Built-in junk rules (`defaults = true`) apply to what no `allow` named,
  so `allow` can force an entry in. TEMPS hides the Super-I/O inputs
  that are unwired or repeat the CPU (`PCH_*`, `TSI*`, `SMBUSMASTER*`,
  `PECI*` on `nct*` / `w83*` chips) and any input that has not changed for
  ten minutes while another on its chip has. The tty also hides an NVMe
  drive's `Sensor 1` and `Sensor 2` (its `Composite` sums them up) and
  `nct6798:AUXTIN2`; the snapshot and the metrics still export them.
  FANS hides a discovered fan that has never turned this run (an empty
  header); once it has spun it stays, so a stall shows.
- A reading below 5 °C or at 127 °C and above is never a temperature
  (unwired inputs read 0, -62 or 127) and is always dropped, even when
  allowed.

Patterns are globs (`*`, `?`; ASCII case ignored) over `chip` or
`chip:sensor`; a sensor matches by its label (`Composite`, `Pump speed`)
or its input (`temp3`, `fan2`). The chip is the hwmon `name` in lowercase
`[a-z0-9_.-]`; two chips of one name get a suffix from the device (the end
of the NVMe serial, `nvme-317k`; else the PCI address, `nvme-01.00`). List
them with `cat /sys/class/hwmon/*/name`. `rename` changes what tty11 shows
(the export keeps the real names):

```toml
[temps]
#enabled = true                    # on by default
#allow = ["k10temp", "nvme*", "nct6798:SYSTIN", "z53"]
block = ["nct6798:AUXTIN3"]
rename = { "nct6798:SYSTIN" = "board", "nvme-842p" = "scratch" }
warn = { "z53" = 42 }              # °C; the chip:sensor match wins over the chip
crit = { "z53" = 50 }

[fans]
enabled = true                     # off by default; then every fan on every chip
block = ["nct6798:fan7"]
rename = { "nct6798:fan2" = "rad top", "z53:fan1" = "pump" }
```

The older `hwmon = "nct6798"` + `channels = [2, 3, 5, 6]` (+ `labels`)
still work, as shorthand for `allow = ["nct6798:fan2", ...]` in that order
(those fans show even at 0 rpm); setting them together with `allow` is an
error.

**SETUP rules** (`watch.toml`, `[setup]`): each `[[setup.field]]` puts one
value on a SETUP row. Built-in rules
([`setup_defaults.toml`](crates/llama-watch/src/setup_defaults.toml)) cover
the upstream llama.cpp, vLLM and SGLang flags; rules in `watch.toml` are
added to them, and `defaults = false` keeps only yours.

```toml
[setup]
defaults = true

[[setup.field]]
row = "spec"              # the row it is drawn on, 1..=8 of A-Z a-z 0-9 _ - .
engines = ["vllm"]        # llamacpp, sglang, vllm, strata, tqllm, openai; absent: any
match = "hyperqwen"       # only commands containing this (case ignored)
source = "env:SPEC"       # where the value comes from, below
kind = "token"            # how it is read, below
# max_chars = 64          # kind "text" only (default 64, at most 96)
label = "method"          # text before the value: "method mtp"
suffix = ""               # text after it: " layers in RAM"
sep = " · "               # separator before this item (default " · ")
map = { mtp = "MTP" }     # value -> the whole item's text
default = "none"          # the item when there is no value (drawn grey)
fallback = false          # true: only when no earlier field of the row drew
group = "prefix"          # with fallback: only the fields of this group count
order = 40                # rows sort by their lowest order, items by theirs
```

Sources: `flag:-c,--ctx-size` (`--flag V`, `--flag=V`; the last one wins;
for a server, only after its entry point, or after the container image
when the command names no server but the engine is known from
`[llama.backends]` or the `/metrics` probe, #67), `env:NAME` (`-e NAME=V`,
`--env NAME=V`, `--env=NAME=V` or `NAME=V` in the wrapper before the
entry point or that image, or anywhere when neither is found),
`json:--speculative-config:num_speculative_tokens` (a key of a JSON
object given to a flag, one level deep), `live:NAME` (`engine`, `ctx`,
`kv_dtype`, `kv_block`, `prefix_cache`, `spec_accept`, `spec_len`,
`expert_hit`, `pcie_share`), `engine:KEY` (#54: a setting the engine
reports about itself, below), `name` (#54: the GGUF quant tag in the
llama-swap model `name`, `Flash Next Q4_K_M`, with kind `quant`; for an
engine whose command names no weights file), `spec:<dotted.path>` (#92: one
value from that model's entry spec, below), or no source at all for a
field that only shows its `default`. Kinds: `number` (drawn with thousands
separators), `token` (at most 16 characters of `A-Z a-z 0-9 _ . + -`; a
path-like value gives only its file stem), `quant` (the GGUF quant tag of
a model file name, `UD-Q4_K_M`), `present` (the flag is there: `on`),
`mib` (a number of MiB drawn as `16.4 GiB`, or `512 MiB` below 1 GiB),
`text` (#114, a `spec:` source, `engine:fit` or `engine:kv_asked` only: a JSON string,
whitespace runs collapsed to one space, controls dropped, cut to
`max_chars`). `max_chars` defaults to 64 and is at most 96; it is an
error on any other kind, and outside 1..=96. `text` on any other source
is an error. An `engine:` source takes `number`, `token` or `mib` (default: as
reported). `present` needs a flag source.

`spec:<dotted.path>` reads `<specs_dir>/<model-id>.json`, the entry spec
for the llama-swap id. The path is 1 to 8 segments of letters, digits and
`_` (`served_context`, `thinking.server_budget`, `model.quant`,
`report.label`). Anything else fails validation: `spec path must be 1..=8
dot-separated segments of letters, digits and _`. A missing key, null, or
a value that is an object or an array leaves the field blank. A number,
boolean or string is read like a `json:` value, and an integral float such
as `20.0` is shown as `20`. A string longer than 1024 characters is dropped
before it is cleaned, so a long path cannot become a file stem. Kinds
other than `text` still draw only a number or a short token, so a sentence
shows nothing. Kind `text` draws the string, cut to `max_chars` and then
to the room on the row; items after it drop before that cut. `map` matches
the sanitised string before the cut and replaces the whole item; `label`
and `suffix` wrap the cut value. A number, boolean, null, object or array
under a `text` rule shows nothing. From 60 rows the block may take nine
rows, title included, so a label row does not push the last row out.

The commented spec block in `packaging/watch.example.toml` puts
`report.label` on a row named `label`, drawn first, and leaves the
engine, quant and parameters on `engine`. At 160 columns that label
fills its row.

`[setup] specs_dir` is the absolute directory of those files. Leave it
unset and the watcher opens no spec file; `spec:` fields stay blank and
the other sources still work. The path is checked when the config loads
(absolute, no `.` or `..` component, 1 to 4096 bytes, no control character)
and is not opened then. A missing directory, or a file that is missing,
larger than 64 KiB, not JSON, nested deeper than 16, or not a regular
file, leaves that model's spec fields blank. The model id is checked
before it becomes a file name: empty, `.`, `..`, a slash, a backslash, a
control character or more than 128 bytes reads nothing, and the path is
never resolved outside the directory. A symlink is not followed, including
a `specs_dir` that is itself a symlink. The file is re-read when the
loaded model set changes; otherwise its mtime is checked about every 60 s
and the body is read again only when the mtime or the size changed. A read
error is logged once per cause (`setup spec: …`), not on every poll.
Nothing is written. The files should hold settings only, not prompts or
secrets. The unit can read `/etc` (`ProtectSystem=strict` leaves it
readable, and the unit sets no `InaccessiblePaths` or `TemporaryFileSystem`);
`ProtectHome=yes` blocks a specs directory under a home directory. The
built-in rules do not use `spec:`. `packaging/watch.example.toml` has a
commented block for this shape.

`engine:KEY` keys are a fixed list the engine parser fills, each a plain
number, a short token or `on`/`off`; nothing else of an engine's report is
reachable. Strata (#54) fills, from `engine`: `engine`, `version`,
`context`, `max_context`, `kv`, `kv_resident`, `expert_slots`,
`expert_cache_mib`, `spec`, `mtp_max`, `lookup`, `spec_min_p`,
`pcie_frac`, `arena_mib`, `pool_workers`, `conversation_cache_slots`; from
`conversation_cache`: `conversation_cache` (`on`/`off`),
`conversation_cache_mib` (its budget, only while on),
`conversation_cache_requests`, `conversation_cache_requests_reused`,
`conversation_cache_reused_tokens`, `conversation_cache_prompt_tokens`,
`conversation_cache_evictions`; `requests` (`totals.requests`);
`max_tokens` (the request in flight); and of the newest finished request
`last_hit_rate`, `last_pcie_share`, `last_decode_tok_s`,
`last_drafts_offered`, `last_drafts_accepted`. The built-in rules show
Strata's rows above. tqLLM (#180) fills `version` (`engine.build`),
`slots` and `context_per_slot` from its snapshot, and `fit` (kind `text`,
at most 96 characters) from `/health`, read once per load and per
`instance_id`; the built-in rules draw `fit` on a row of its own after
`ctx`:

```text
    engine   tqLLM 0a1b2c3
    ctx      32,768 · kv bf16
    fit      2 slots x 32k fit in 22.5 GiB
    experts  host 20.0 GiB
    spec     DFlash2 · n-max 4 · 66 %
    think    budget 2,048 · on
    serve    2 slots
    sample   temp 0.6 · top-p 0.95
```

With no `--kv`, `-ctk` or `-ctv`, `kv bf16` is grey: tqLLM's memory fit
may pick a smaller KV and says so only in `fit`. `engine:kv_asked` (kind
`text`) is the KV the command asked for (`q8`, or `q4/tcq2` when K and V
differ), absent when it named none, and `--` when a value given is not a
token or the flags were not read as tqLLM's; the KV is then unknown, not
`bf16`.

Whatever a rule says, only numbers and short
tokens leave the launch command, never a path or a raw argument, and the
command itself is not kept. A bad rule (unknown kind or source, text too
long) fails `watch.toml` validation with its index:
`setup.field[3]: unknown kind "nubmer"`. `packaging/watch.example.toml`
has a copy-paste block for a vLLM container configured by `-e` env vars.

**Job view** (`watch.toml`, `[jobs]`): a batch job writes a JSON status
file; while a fresh file says `running` and llama-swap's `/running` list
is empty (or llama-swap is down), tty11 shows that job in place of
GENERATION, PROMPT, the charts, SLOTS and RECENT. The header, the meters,
FANS and TEMPS stay. Leave `dir` unset and nothing is opened.

```toml
[jobs]
dir = "/var/lib/llama-bored/jobs"   # absolute; unset opens nothing
stale_s = 180                       # 10..=3600; default 180
```

The format, the caps, and a reference Trainer callback are in
[`docs/job-status.md`](docs/job-status.md). Files are `<name>.json`
directly in `dir`, at most 64 KiB, opened without following a symlink.
Up to 64 names are collected and the eight newest by mtime are read, at
most once a second. A file older than `stale_s` is not shown. A writer
must write more often than `stale_s`. When a model is serving, the
inference view stays and a one-line note names the live job. Job data
does not enter the snapshot.

**tty11 colours** (`watch.toml`, `[tty]`): the console has 16 colour slots,
and llama-watch loads its own palette into them, built from the LCD's heat
ramp (deep blue through violet and magenta to red, blackbody gold for
warnings, greys for text, black background). The RGB LEDs follow the same
ramp up to red, then hold deep red instead of the gold tail (#93):

```toml
[tty]
palette = "llama"  # default; "vga" keeps the kernel's VGA colours
```

The watcher sends the palette (`ESC ] P`) at start and with every full
redraw, and the unit's stop step (`llama-watch tty-reset`) puts the kernel's
colours back (`ESC ] R`), so a later login on tty11 is unaffected. Other
consoles are never touched. Set `palette` in `cast.toml` to the same value;
llama-view takes `--palette` (default `llama`).

## Watch tty11 over SSH or in tmux

`llama-view` mirrors tty11 read-only in any terminal. Its user needs the
`llama-view` group (`sudo usermod -aG llama-view $USER`, then log in again).

```sh
llama-view            # tty11, 10 fps; q or Ctrl-C quits
```

**Colours.** By default llama-view sends the exact colours tty11 shows, so
the terminal's colour theme does not repaint the dashboard:

- `--colors auto` (default): truecolor when `COLORTERM` is `truecolor` or
  `24bit`, else the nearest xterm-256 colour (indices 16-255, which themes
  leave alone).
- `--colors truecolor`: 24-bit SGR with tty11's RGB. SSH does not forward
  `COLORTERM`, so pass this (or set `LLAMA_VIEW_COLORS=truecolor`) when your
  terminal supports 24-bit colour.
- `--colors 256`, `--colors 16`: 256 colours, or the terminal's own 16
  (through its theme).
- `--palette llama|vga`: match `[tty] palette` in `watch.toml` (default
  `llama`).

In truecolor and 256 colours a full block (`█`) is sent with its
background set to its own colour (#120). A terminal that draws the glyph
from an anti-aliased font can leave a pixel row of the cell short of the
colour, which shows as thin lines between stacked blocks; the background
always fills the cell. `--colors 16` is left as it is. The eight-colour
background limit is the Linux console's.

`LLAMA_VIEW_COLORS` and `LLAMA_VIEW_PALETTE` set the same from the
environment, for saved SSH sessions that cannot pass flags; a flag wins.

**In tmux.** llama-view is made to live in a pane:

- It follows the pane's size and tty11's (which `[tty] size` or the font can
  change) every frame and repaints in full on any change. A pane smaller
  than tty11 shows the top-left corner (header, meters, RECENT) and a last
  line naming both sizes; `--fit center` shows the middle instead, and
  `--offset-x` / `--offset-y` pan.
- Each frame is one synchronized update (`ESC [ ? 2026 h`/`l`), so tmux 3.4+
  shows no tearing; only changed cells are sent.
- With focus events on, it drops to 1 frame a second while its pane is
  unfocused or the client is detached, and returns to `--fps` on focus.
- The pane title (`#T`) is `llama-view: <model> (<engine>) · <host>`, the
  model and engine read from tty11's header; the engine is its short name,
  left out when `<model> (<engine>)` would pass 40 characters. `--tmux-window-name` (or
  `LLAMA_VIEW_TMUX_WINDOW=1`) also names the tmux window after the model.
- It never rings the bell and never captures the mouse.

```tmux
# ~/.tmux.conf
set -g focus-events on                 # 1 fps while the pane is unfocused
set -as terminal-features ',*:RGB'     # tmux 3.2+: pass truecolor through
set -g allow-rename on                 # only for --tmux-window-name
set -g pane-border-status top          # optional: show #T on the pane border
```

Without the `RGB` feature tmux turns 24-bit colour into 256 colours itself
(`auto` picks 256 inside tmux anyway unless `COLORTERM` says truecolor).

`q`, `Ctrl-C` and `Ctrl-\` quit and restore the terminal. llama-view installs no
signal handlers (no `unsafe`): SIGWINCH is not needed (the size is polled),
and SIGTERM or SIGHUP end it without a restore. After a SIGTERM run `reset`,
or just start llama-view again: its exit turns canonical input and echo back
on whatever state it found.

**Dedicated console (#104).** `--kiosk` (or `LLAMA_VIEW_KIOSK=1`) is for
running llama-view as the only program on a console of its own, started and
respawned by a display manager such as kmscon rather than typed by hand:

```sh
runuser -u <llama-view-user> -- \
  /usr/local/libexec/llama-bored/llama-view --kiosk --colors truecolor --fit center
```

`<llama-view-user>` is an account in the `llama-view` group, as above. In
kiosk mode the keyboard does nothing (raw mode still turns off local echo
and `Ctrl-C`, but every byte read is discarded), stdin closing exits 0 so
the supervisor can respawn it, and a missing or unreadable console source
(for example while `llama-watch` restarts and briefly deallocates the VT)
shows a status line and keeps retrying every 2 seconds instead of exiting.
A terminal write failure (the console is gone) also exits 0; only a usage
error exits 2.

**Original characters and exact RGB: the grid source (#107).** `llama-view`
mirrors the console, so it can only show what the console font has: model
text is transliterated to ASCII there (`café` reads `cafe`, `→` reads `>`).
llama-watch can also publish each frame as a file that keeps the original
characters, and `llama-view --source grid` draws that on a full-Unicode
terminal. In `watch.toml` (off by default; with it off nothing is written):

```toml
[grid]
enabled = true
path = "/run/llama-watch-grid/grid"   # default
# size = "213x60"   # COLSxROWS, 160x26..=1024x512; unset keeps the console size
# exact_colors = true   # default when the file is on; false writes palette RGB
```

`size` is optional. Leave it unset, or set it equal to the console's actual
size, and with `exact_colors = false` the file is that console frame. A
different size, or exact colours left on, is a second layout of the same
data on the grid thread, and that layout is what the file carries; the
console keeps its own size and its palette colours. The limits are the same
as `[tty] size` (160x26 through 1024x512). The cost grows with the IN and
OUT text. On one machine, a release build measured the model clone, the
213x60 layout beside a 192x60 console, and the grid compare: CPU time
(`utime` + `stime`), the median of three runs. With no IN/OUT text the
layout was 36.7 µs per frame, 0.0367% of one core at 10 frames a second.
With IN and OUT at their 32768-character maximums it was 640.2 µs, 0.6402%
of one core. An 8192-character IN was 68.6 µs, 0.0686% of one core. The
clone was 1.4 µs and the compare 9.6 µs on the light frame, and 2.7 µs and
11.0 µs on the full frame. The ignored test `measure_second_layout_cost`
prints the same report.

`exact_colors` defaults to true when the file is enabled (#116). Filled
cells of the spectrum bars (CPU, GPU, POWER, LOAD, ACTIVITY, the fans, the
slot context bars and the two rate scales) take the activity ramp at that
cell's position. The big digits take the ramp of their value, shaded by
row. Each filled chart cell takes the ramp of the level its row stands for.
A temperature reading with warn and crit thresholds takes a ramp anchored
to those marks: the normal colour until 10 degrees under the warning, the
`#FFD050` stop four degrees under it, the warn colour at the warning, and
the crit colour at the critical mark. Capacity bars,
the RECENT bars, labels, the empty bar track and other text stay on the
palette. The console draws the palette step
either way. `false` writes each cell's palette RGB, and when the size
matches it reuses the console frame, so the file is today's. No exact
colour is stored per cell while the file is off. What the second layout
costs, and what the console layout costs against the build before it, is
in `packaging/watch.example.toml`.

The file is rewritten atomically (temp file and rename) when the frame
changes and at least once a second, so a reader can tell a live writer from a
stale file; writing happens on a thread of its own and a failure is logged
once and never stops the dashboard. Each cell is one Unicode scalar and an
RGB: the ramp when that cell has one and exact colours are on, otherwise
the palette slot (`[tty] palette`). A character is shown when a
terminal draws it as exactly one cell (ASCII, Latin, Greek, Cyrillic,
punctuation, arrows, maths, box drawing); CJK, emoji, bidi controls, zero-width
and combining characters fall back to the console's glyph. The format is in
`llama_core::gridfile`.

```sh
llama-view --source grid                       # /run/llama-watch-grid/grid
llama-view --grid /path/to/grid --colors truecolor
```

`--grid PATH` implies `--source grid`; `LLAMA_VIEW_SOURCE=grid` is the
environment form. `--colors`, `--palette`, `--fit`, `--offset-x/y`, `--once`
and the title work as with the console. In 256 and 16 colours an RGB equal
to a palette slot gives exactly what the console path gives for that slot.
With exact colours on, a ramped cell is not a palette slot, so those
viewers show the nearest colour. `exact_colors = false` gives them the
console's colours.

llama-view reads the file as untrusted data: a bad magic, a size over
1024x512 or a length that does not match is refused, and a scalar that is
not safe as one cell is drawn as U+FFFD. Without `--kiosk` a missing or bad
file exits 1; a file with no update for over 5 s is shown as it is. With
`--kiosk` any of those, and a stale file, show a status line (`waiting for
grid - no update for 17 s`) and retry every 2 seconds.

For a dedicated console (kmscon, as in #104), use the grid source with the
account in group `llama-view`:

```sh
runuser -u <llama-view-user> -- \
  /usr/local/libexec/llama-bored/llama-view --kiosk --source grid --colors truecolor --fit center
```

`/etc/tmpfiles.d/llama-bored.conf` creates `/run/llama-watch-grid` next to
the snapshot directory as `2750 llama-watch:llama-view` (setgid, so the
files inherit the group, `0640`). The unit does not run a command to do
this: with the tty11 hangup options, that command would hang up the console
under the running watcher. `/run/llama-watch` stays `0750 llama-watch:llama-watch`.

**Privacy.** The grid file holds the same prompt and response text tty11
shows (`--no-text` and `[tty] show_text = false` leave it out here too). It
is readable by group `llama-view` only; do not widen that, and do not point
`path` into a directory other accounts can read.

## Watch tty11 on a TV

`llama-cast` shows the dashboard as a live video on DLNA/UPnP players on
your LAN. Tested with Roku Media Player on TCL Roku TVs. It announces a
media server over SSDP and streams 1920x1080 H.264 in MPEG-TS at 2 frames
per second. `source` is `tty` (tty11, the default) or `grid` (the grid
file, each cell in its own RGB). Each viewer gets its own `ffmpeg`, two at
a time by default. One source address holds one of those streams
(`max_clients_per_ip`, default 1). A viewer that stops reading is dropped
after `stream_idle_timeout_s` seconds (default 15) and its encoder is
killed. ffmpeg is a program you install; llama-bored does not
bundle it ([THIRD-PARTY.md](THIRD-PARTY.md)).

`encoder` defaults to `auto`. At start llama-cast runs that ffmpeg once
(`-hide_banner -encoders`) and picks libx264, then libopenh264, then a
hardware H.264 encoder only when neither software encoder exists. Software
x264 is the one to keep: best text at 2 fps, plays everywhere, and it does
not use a GPU that is busy with inference. With libx264 the stream is the
same as before. The choice is made once, at start: after installing or
upgrading ffmpeg, restart llama-cast. The shipped unit allows only
`/dev/vcsa11`, so a hardware encoder usually cannot open a GPU device. Grid
mode needs no new access: the unit is already in the `llama-view` group,
which can read the grid directory.

The stream is tuned to start fast on a TV (#20). Each viewer's stream
begins with PAT, PMT and a keyframe, and is encoded for low latency (no
B-frames, no lookahead). The defaults below are in `cast.toml`:

| Key | Default | What it does |
|---|---|---|
| `bitrate_kbps` | `4000` | Constant bitrate. Only libx264 pads a still screen to that rate; libopenh264 and the hardware encoders do not, so a TV that waits for a fixed amount of data (Roku Media Player) starts a still dashboard more slowly with them. With libx264 the buffer fills in about a second. `0` turns the rate off: least bandwidth, slowest start. 500..=20000. |
| `keyframe_s` | `1` | Seconds between keyframes, 1..=10. |
| `preroll_s` | `3` | Seconds of the first frame each new viewer gets at once, 0..=10. The picture then runs this far behind tty11. |
| `encoder` | `auto` | H.264 encoder to ask ffmpeg for. `auto` probes once and picks `libx264`, then `libopenh264`, then `h264_nvenc`, `h264_qsv`, `h264_vaapi`, `h264_amf` or `h264_v4l2m2m` only when neither software encoder exists. Pin one of those names to require it. |
| `source` | `tty` | `tty` reads `/dev/vcsa11`. `grid` reads the grid file and paints each cell's own RGB. |
| `grid` | `/run/llama-watch-grid/grid` | Absolute path of that file. Opened only when `source` is `grid`. |
| `font` | `12x24` | `12x24`, `12x22`, `10x18` or `9x18`. In tty mode it must match `[tty] font` (`9x18` is not a tty11 font). Omit it in grid mode and the cast picks the largest shipped font whose cells fit in 1920x1080, or the smallest, cropped from the top-left, when none fits. A 213x60 grid at 9x18 is 1917x1080. A set value is used as written. |
| `max_clients_per_ip` | `1` | Streams from one source address, `1..=max_clients`. A further stream from that address is `503` and does not start `ffmpeg`. |
| `stream_idle_timeout_s` | `15` | Seconds without a successful stream write before the viewer is dropped and its encoder is killed. `5..=300`. |
| `stream_text` | `false` | When false, `check` and `run` refuse while `[tty] show_text` is true (the watch default, so tty11 and the grid include prompt and output text). Set `[tty] show_text = false` in watch.toml, or set this to `true` to cast that text on purpose. A missing, unreadable, or unparseable watch.toml is refused the same way. |

Each viewer uses `bitrate_kbps` of LAN bandwidth. If the TV still waits,
raise `preroll_s` or `bitrate_kbps`.

The stream stays 4:2:0: brightness keeps full detail and colour has half
the detail in each direction, because TV players do not play 4:4:4.
ffmpeg's default RGB-to-YUV conversion for this 1920x1080 path is BT.601.
llama-cast converts with the BT.709 matrix in limited range and tags the
stream (primaries, transfer, matrix and range), so a 1080p player, which
assumes BT.709, shows the colours that were sent.

A missing, unreadable, refused or stale grid (no update for over 5 seconds)
keeps the last good frame and draws `waiting for grid - no update for 17 s`
in grey on the last row of that frame that fits in the picture. A FIFO or
any other non-regular file at the grid path is unreadable and does not stall
the stream. Before any good frame the picture is black with that notice
centred. `palette` is ignored in grid mode.

The shipped `allow` is loopback (`127.0.0.1/32`). Add the TV's `/32`, for
example `["192.168.1.40/32", "127.0.0.1/32"]`. Any host in `allow` can watch
whatever the picture shows. tty11 and the grid file include the IN/OUT
prompt and completion panels whenever `[tty] show_text = true` in
watch.toml (the default), so an allowed peer can read prompt and output
text unless that key is false. `check` and `run` refuse in that case,
and when watch.toml is missing, unreadable, or unparseable, unless
`stream_text = true`. In tty mode it reads tty11's screen read-only.
In grid mode it reads the grid file. It also reads watch.toml, read-only,
to see whether text is on. It writes no file, and connects to nothing. The
installer installs it but never enables it.

1. Edit `/etc/llama-bored/cast.toml`: set `listen` and `interface_addr` to
   this host's LAN address and add the TV's `/32` to `allow`. For
   tty mode, set `font` and `palette` to the same values as `[tty] font` and
   `[tty] palette` in `watch.toml`. For the grid, set `source = "grid"`
   and leave `font` unset unless you want one size.
2. Keep `llama-cast.service` in step with the config. `IPAddressAllow=`
   must be `allow` plus `239.255.255.250/32`, and `SocketBindAllow=` must be
   `tcp:<listen port>` and `udp:1900`. Use a drop-in, as the unit's comments
   show.
3. Check the config, then enable the unit:

   ```sh
   sudo /usr/local/libexec/llama-bored/llama-cast check --config /etc/llama-bored/cast.toml
   sudo systemctl enable --now llama-cast
   ```

4. Open SSDP and the stream port to your LAN in the firewall, for example:

   ```sh
   sudo firewall-cmd --permanent --zone=internal --add-port=1900/udp --add-port=19478/tcp
   sudo firewall-cmd --reload
   ```

5. On the TV, open Roku Media Player, choose **llama-bored (HOST)**, then
   **tty11 on HOST**, HOST being this machine's host name.

The TV lists each server by its name, so the default `name` carries the
host name: two servers, or one and a stale entry the TV kept for it, are
told apart (#21). `name` and `title` (the video's title) in `cast.toml`
replace `{host}` with the host name's first label (letters, digits, `-`
and `_`, at most 32 characters); without `{host}` they are used as
written. A `cast.toml` from an earlier release that sets `name = "llama-bored"`
keeps that name; change it to `"llama-bored ({host})"` or remove the line.
The device id the TV keys an entry on is a hash of `/etc/machine-id`:
stable on this host and different on another, and it does not reveal the
machine id. llama-cast says goodbye over SSDP when it starts and twice
when it stops, so a TV drops an old entry sooner.

## Troubleshooting

| Symptom | What to check |
|---|---|
| "no NZXT Kraken Z LCD (1e71:3008) found" | `lsusb -d 1e71:`. Other NZXT models are not supported |
| kraken-lcd exits: no `z53` hwmon | The `nzxt-kraken3` driver is not bound: `cat /sys/class/hwmon/*/name` |
| `install.sh` refuses the tree | Commit or stash, publish on `origin/main`, `git fetch origin`, re-run `scripts/check.sh`, and install from a root-owned tree that is not group- or world-writable |
| `install.sh`: "a previous install failed" | Run the rollback in `ROLLBACK_PENDING`, then retry |
| LCD says **no data** | llama-watch is stopped or failing: `journalctl -u llama-watch` |
| LCD says **AI down** | llama-swap is not answering at `[llama] url` |
| LCD frozen, `journalctl -u kraken-lcd -p crit` shows `cooling guard halted` or `cooling guard latch is present` | The cooling guard tripped. A pump latch (`reason=fan1_input`) clears itself after 10 minutes of normal pump operation, up to 3 times a day. Otherwise check the cooler, read `/var/lib/kraken-lcd/halted`, then `sudo /usr/local/libexec/llama-bored/kraken-lcd clear-halt` and restart kraken-lcd |
| `show-image`: interface 0 is bound | kraken-lcd is running. Stop it first |
| LCD or RGB stops after a replug or resume | The hidraw node got a new number; restart `kraken-lcd` or `llama-light` |
| Gauge never passes ~50, or pegs at idle | Tune `[load] cpu_limit_w` and the idle watts; the ACTIVITY row shows the source |
| tty11 IN/OUT empty | `LLAMA_SERVER_SLOTS_DEBUG=1` for llama-server, and `[tty] show_text` |
| tty11 chart shows odd glyphs | The font did not load; set `chart_glyphs = "halves"` |
| RGB does nothing | `lsusb -d 0b05:18f3`, `ls -l /dev/llama-light/aura`, `journalctl -u llama-light` (`aura absent (...)` names why), `/usr/local/libexec/llama-bored/llama-light check --config /etc/llama-bored/light.toml`. Only one RGB tool (OpenRGB, vendor tools) at a time |
| Keyboard stays on its own lighting | `lsusb -d 1b1c:1b48`, `ls -l /dev/llama-light/keyboard`, `[keyboard] enabled = true`. Only one RGB tool (ckb-next, OpenRGB) at a time. Plugged in after llama-light started: it restarts itself to pick it up |
| All fans show one colour with `aura.chain[N]` | The fans are on a splitter. Use `fans = "mirrored"` or daisy-chain them |
| Prometheus gets no answer | `allow`, `IPAddressAllow=` (and `llama-metrics check`'s warning when they differ), and the firewall; `llamabored_exporter_rejected_connections_total` counts refusals |
| llama-cast refuses while `show_text` is true | tty11 is showing prompt and output text. Set `[tty] show_text = false`, or set `stream_text = true` in `cast.toml` |
| llama-cast cannot confirm `show_text = false` | watch.toml is missing, unreadable, or unparseable. Install it with `[tty] show_text = false`, or set `stream_text = true` in `cast.toml` |
| `llamabored_snapshot_stale` is 1 | llama-watch is down or behind |
| `llama-view`: permission denied | Join `llama-view`, then log in again |
| LCD stays on stock | Another tool (CoolerControl, liquidctl scripts) may drive the LCD. Run one |

## Uninstall and rollback

**One install run:** `install.sh` prints the exact commands that undo it. A
failed run also saves them to `/usr/local/libexec/llama-bored/ROLLBACK_PENDING`,
and the next install refuses until you run them. Stop the writers first.

**Full uninstall:**

```sh
sudo systemctl disable --now llama-metrics llama-light kraken-lcd llama-watch
sudo rm -rf /usr/local/libexec/llama-bored /usr/local/share/llama-bored /etc/llama-bored /var/lib/kraken-lcd
sudo rm -f /usr/local/bin/llama-view /etc/sysusers.d/llama-bored.conf \
  /etc/systemd/system/{kraken-lcd,llama-watch,llama-light,llama-metrics}.service \
  /etc/udev/rules.d/{71-kraken-lcd,72-llama-view,93-kraken-lcd-hidraw,94-llama-light-hidraw}.rules
sudo rm -rf /etc/systemd/system/llama-metrics.service.d   # the IPAddressAllow= drop-in, if you made one
sudo systemctl daemon-reload && sudo udevadm control --reload
sudo udevadm trigger --action=change --subsystem-match=hidraw
sudo udevadm trigger --action=change --attr-match=idVendor=1e71 --attr-match=idProduct=3008
for u in kraken-lcd llama-watch llama-light llama-metrics llama-cast; do sudo userdel "$u"; done; sudo groupdel llama-view
```

Close the firewall port if you opened it. Nothing on the devices needs
undoing: the Kraken's frame memory and the Aura direct colours are RAM, and
the board's stored lighting effect returns at the next power cycle.

## Credits and license

Built with Claude Code and Grok: Claude (Opus, Fable) for design, review,
security and much of the code; Grok CLI for many of the builds.

MIT; see [LICENSE](LICENSE). The console
font is derived from Hack (MIT, with Bitstream Vera portions) and the LCD
renderer bundles Inter (SIL OFL 1.1); see [NOTICE](NOTICE). Not affiliated
with NZXT, ASUS or Corsair.
