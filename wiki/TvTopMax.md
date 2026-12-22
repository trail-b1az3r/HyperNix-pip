# tvtop-max — the machine, and the run on it

```bash
tvtop-max                          # find the busiest Python run, its script and its log
tvtop-max -s                       # phone layout: one column, 40-56 columns wide
tvtop-max -l train.log -S train.py # name the log and script yourself
tvtop-max -P 4242                  # watch that process
tvtop-max --hide procs,modules     # start with panels hidden
tvtop-max --price 0.31 --currency USD   # your own electricity price (otherwise: your time zone's)
tvtop-max --region US-CA           # another place's average price
```

[tvtop-pro](TvTopPro.md) shows how the machine is doing. tvtop-max shows
that too, and also what the run on the machine *is*: which script, which
HyperNix modules and libraries it pulls in, which model it builds, which
Pressure Cooker it steps with, what its log says, and what is wrong with
it. It is an [OpenTUI](https://opentui.com/docs/) app on Bun, like
`hyped-pro`, in the HyperNix site's colours. tvtop-pro stays installed
and needs no Bun.

## The panels

Each panel's number toggles it, the way btop's do.

| Key | Panel | Shows |
|---|---|---|
| 1 | cpu | Total and per-core meters, and a history graph |
| 2 | mem | RAM, swap, cached and free, and a history graph |
| 3 | gpu | Utilisation, VRAM, power and temperature, from `nvidia-smi` |
| 4 | training | Step out of total, loss, learning rate, the measured speed in steps a second (with the log's own throughput beside it), the ETA and the clock time it finishes, the machine's power and what it costs, and a loss graph. It says so when the log has not moved for ten minutes. |
| 5 | pressure cooker | Every Pressure Cooker the script uses, called or passed as `optimizer_class=`: its generation, the arguments it was given, whether it is deprecated, and the learning rate the log reports now |
| 6 | model | The architecture: from a `new_oven(arch=…)` call, a `preheat("repo")` snapshot, or a `config.json` beside the run. Shows the estimated parameter count, the sizes the script set and the preset's defaults. |
| 7 | logs | The log's last lines, errors in red and warnings in amber. ↑↓ scroll back, End follows again. |
| 8 | warnings | What is wrong, from the script and from the log, errors first (see below) |
| 9 | modules & libraries | The HyperNix modules the script imports, each with its one-line summary and any deprecation; the libraries with their installed versions; anything not installed; local and standard-library imports |
| 0 | processes | The busiest Python processes. The one being watched is marked. |

Five more are hidden until **Shift+1** … **Shift+5** (or `--show temps,audio,…`):

| Key | Panel | Shows |
|---|---|---|
| ⇧1 | temperatures | The CPU package, the GPU, and each core where the driver reports it (Intel `coretemp`, mapped onto logical CPUs through the CPU topology). AMD's `k10temp` reports the package (Tctl) and each CCD (Tccd), not each core, and the panel says so. |
| ⇧2 | sound | The default output: its volume **in decibels as the sound server reports it** (PipeWire/PulseAudio, or ALSA) — never worked out from a percentage — whether something is playing, the level of what is playing (peak and RMS in dBFS, sampled from the output's monitor), and a warning when it is loud. On macOS, which reports only a percentage, it says so. |
| ⇧3 | disks | Each filesystem's use, and read/write speeds |
| ⇧4 | network | Each interface's download and upload speed and totals |
| ⇧5 | system | Host, OS, uptime, load against the core count, process count, battery |

The cpu panel shows each core's temperature beside its meter. The mem
panel's bar is **used ÷ total**, the same numbers it prints: used is the
memory that cannot be reclaimed (total − `MemAvailable` on Linux; app +
wired + compressed on macOS, as Activity Monitor counts it), and inside a
container with a memory limit the limit is the total. Before 0.72.8 the
bar came from psutil's percentage and the numbers from psutil's
differently-defined *used*, so they disagreed. Below them, the processes
holding the most memory, with how fast each is growing.

### Loud audio

While audio plays, an output gain at or above **−6 dB** is called loud,
and above **0 dB** (amplified past 100%) unsafe; the warning appears in
the header whichever panels are shown, in the sound panel and among the
warnings. The decibels are the gain the sound server applies — the
level at your ears also depends on the speakers or headphones, which
nothing here can measure. `TVTOP_MAX_LOUD_DB` moves the threshold.

## Warnings

From the script, read with `ast` and never run:

- a module that is not installed here;
- a deprecated HyperNix module, with what to use instead;
- a deprecated Pressure Cooker generation (V1, V3);
- `torch.load` without `weights_only=True`, which can run code hidden in
  the file;
- no seed set, so two runs will not match;
- a training script that saves no checkpoint, so a crash loses the run;
- a script that does not parse.

From the log's last 2,000 lines, each message counted once however often
it repeats:

- tracebacks, exceptions, out-of-memory errors, a NaN or infinite loss,
  and a process killed by the OOM killer;
- `…Warning:` lines and `WARNING` lines.

## The ETA

The ETA is the time the run will really take at the pace it is going.
tvtop-max times the steps themselves: when each step was reached, from
the log line's own timestamp where it has one (`2026-12-09 14:03:07`,
ISO 8601, `[14:03:07]`, `ts=<unix>`), else from when tvtop-max read the
line. The pace is the steps over the time across the last ten minutes,
pauses for evaluation and checkpoints included. So:

* opened on a log with timestamps, it knows the ETA in the first frame;
* opened on one without, it says **measuring…** until a few new steps
  have come in (seconds, for most runs), and then gives the ETA. It
  never shows a number it has no grounds for;
* `±` is how much the pace has varied, scaled to the steps left; it
  narrows as the run goes on. `at 21:07` is the clock time it should end;
* **stalled** means no step for ten times the usual time between steps
  (at least two minutes); **done** that the last step is in.

A `throughput=` or `tput=` in the log is shown as the log wrote it, but
never divided into the steps left: most logs mean tokens or samples a
second, not steps. tqdm's `it/s` (and `s/it`) are steps, and are used
until the steps' own times give a rate. A percentage counts as progress
only on a progress bar (`40%|████`) or after `progress`, never "GPU 99%".

Before 0.73.2 the ETA divided the steps left by `step / (time tvtop had
been open)`. Opened at step 5,000, the run looked like thousands of
steps a second, the ETA read seconds, and it crept up to its real value
over as long as tvtop-max had been open (50 minutes after 10, on one
run). A bare throughput in tokens made it read under a second.

## Power and cost

Below the ETA:

```
power 182W  cpu 64W  gpu 118W
cost  $0.049/h  so far $0.12  to finish $0.31
      $0.27/kWh · US Pacific time (California, Washington, Oregon, Nevada) (from the time zone)
```

**Power** is what can be read on this machine:

| Part | Read from | When it cannot be |
|---|---|---|
| CPU | the kernel's RAPL energy counters (`/sys/class/powercap`, Intel and AMD) or an energy hwmon (`amd_energy`, `zenpower`): the joules between two frames | the counters are often readable only by root. The power is then estimated from the CPU's load and marked **(est.)**. `TVTOP_CPU_TDP` sets the estimate's full-load watts; `TVTOP_CPU_WATTS` fixes it. |
| GPU | every card `hypernix.system.gpus` sees (`nvidia-smi`, `rocm-smi`, `amd-smi`), summed; `amdgpu`'s `power1_average` for an AMD card they give no power for; on a Mac, `powermetrics` when `sudo -n` lets it run | not shown |
| the rest | nothing a program can read: the board, memory, drives, fans, the power supply's losses | `TVTOP_BASE_WATTS` adds a fixed amount |

**Cost** is the power times the price of a kilowatt-hour: per hour now,
so far (the energy since tvtop-max opened), and **to finish** (now ×
the ETA). The price comes, in this order, from `--price`/`--currency`,
`TVTOP_PRICE_PER_KWH`/`TVTOP_CURRENCY`, `~/.hypernix/tvtop/price.json`
(`{"price_per_kwh": 0.31, "currency": "USD"}`), `--region`/`TVTOP_REGION`,
and otherwise **your location, from the system time zone** (`TZ`,
`/etc/localtime`), which gives the country and, in the US and Canada,
the region. Nothing is looked up on the network. The table holds 2026
household averages (EIA by state, Eurostat for the EU, national
regulators elsewhere): approximate, since tariffs vary by supplier and
plan, so set yours for an exact figure. With no time zone it knows (a
server in UTC, say), the cost line says how to set a price.

## Finding the run

With no options, tvtop-max watches the busiest Python process that is
not itself. It reads the script from that process's command line: the
first argument that is not an option. For `torchrun`, `accelerate
launch`, `deepspeed` and `python -m torch.distributed.run`, it is the
first `.py` file after the launcher's own options. The log is found the
way tvtop-pro finds one, in the run's working directory, or else among
the files the process has open.

The log search goes at most 5 folders deep and stops after 2 seconds or
50,000 entries. It skips virtualenvs, `node_modules`, `site-packages`
and hidden folders, except `.hypernix` and `.runs`, so a run kept in
`.runs/<name>/…` is found. `-l` names a log anywhere. The search runs in
the background: the panels fill in as soon as the bridge starts, and the
footer says what it is still waiting for.

`-S` names the script. Then tvtop-max watches only a process that is
running that script. If none is, it watches no process, rather than
guessing. The header always says which script, log and process are in
use.

The script is only ever read: tvtop-max never imports or runs it, so
watching a run can never start a second one. Reading the model presets
imports torch once, in the background, and the panels fill in when it
finishes. On a machine with no torch the model panel still shows what
the script passed.

### A run with no log, on a text console

Some runs write nothing to a file: their output is only on the screen of
a Linux text console, such as a headless box's login console or
Ctrl+Alt+F2. When no log is found and the watched process prints to
`/dev/tty0`, `/dev/tty1`, `/dev/tty2` or `/dev/tty3`, tvtop-max reads
that console's screen from `/dev/vcsN` (Linux keeps every virtual
console's text there). `--tty N` names a console instead, including ones
above 3, and then watches the Python process on that console.

Each refresh, the lines that scrolled onto the screen are appended to a
private file, `~/.hypernix/tvtop-max/ttyN.log` (mode 0600). That file is
then the log, so steps, loss, the ETA and warnings work as they do for
any other log. The line under the cursor, which a progress bar may still
be redrawing, is shown at the bottom of the logs panel but only written
to the file once it moves up. The header shows `ttyN screen` as the log.

```bash
tvtop-max            # a run on tty0-tty3 with no log is found by itself
tvtop-max --tty 2    # the run on tty2
```

Reading `/dev/vcs*` needs root or the `tty` group on most distributions.
Without it, the footer says so: run `sudo usermod -aG tty $USER` and log
in again, or run tvtop-max with sudo. Only what is on the screen can be
read, so output that scrolls past a full screen between two refreshes is
lost; a refresh of one second (the default) keeps up with most training
loops.

## Phone layout (`-s`)

`-s` stacks the panels in one scrolling column, sized for a phone's SSH
app (Termius, Blink, a-Shell: 40-56 columns in portrait), with the
training and warnings panels first. It is also chosen automatically on a
terminal narrower than 72 columns, and `s` switches layout at any time.
On a desktop, `-s` stays 56 columns wide, so it previews what the phone
will show. j/k, the arrows, Page Up/Down and Space scroll it.

## Keys

| Key | Does |
|---|---|
| `0`-`9` | Toggle a panel |
| Shift+`1`-`5` | Toggle the five hidden panels |
| ← | Select the next panel (Shift+← the previous); it is outlined and marked ▸ |
| `d` | Deselect |
| `o` | Change the selected panel's sort: cpu by core, busiest or hottest; memory users by most used, least used or fastest growing; processes by cpu, memory, age or pid; temperatures; disks; network |
| → / Shift+→ | Scroll the selected panel sideways when its lines are wider than it (logs, processes, modules, model, memory, disks); the title shows ⇆ and how far |
| `s` | Switch between the wide and phone layouts |
| `p` | Pause sampling |
| `r` | Look for the run, script and log again |
| ↑ ↓ / `j` `k` | Scroll the log (wide) or the column (phone) |
| End / `f` | Follow the log again |
| `q` / Esc / Ctrl-C | Quit |

## How it is built

- `hypernix.monitoring.tvtop_max` is the launcher. It finds Bun, installs
  `@opentui/core` on first run the way `hyped-pro` does (into
  `~/.hypernix/tvtop-max/<version>` when the install is read-only), and
  starts the app.
- `hypernix.monitoring.tvtop_max_bridge` is the Python side. It speaks
  hyped-pro's JSON-lines protocol and answers `info`, `frame` and
  `rescan`. Its numbers come from the same source as tvtop-pro
  (`TVTopPlusPlus`), so the two dashboards agree.
- `hypernix.monitoring.run_inspect` reads the script and the log.
- `src/hypernix/monitoring/tvtop_max_app/` holds the TypeScript. Panels
  and layout are pure functions with their own `bun test` suite, and CI
  runs it with the type check.

`TVTOP_MAX_DEBUG=1` prints what the launcher runs. `HYPED_PRO_BUN` points
it at a particular `bun`, as it does for hyped-pro.
