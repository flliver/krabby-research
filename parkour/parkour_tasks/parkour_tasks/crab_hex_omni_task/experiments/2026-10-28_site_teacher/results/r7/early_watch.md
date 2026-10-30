# Step 8 early-read watcher (`scripts/early_watch.py`)

The watcher runs the frozen decision-4 / B5 early read (`step8_early_lines.json`, `scripts/early_read.py`) at
site-stage iterations 3000 and 6000. It runs on CPU while seed A's chain trains, with no GPU and no Kit. It never
calls `pipeline.py`, never signals or kills a process, and never uses `pgrep`. Product code is untouched: code_sha
`525161a7…` and eval_sha `4f04a278…` were the same before and after.

## BLOCKER: the frozen file does not validate today

`early_read.py --check-frozen` currently fails on one dependency:

```
readout.py: sha256 0ba24de182f3 != frozen d9d1ee7e1791
```

- `scripts/readout.py` has uncommitted edits made at 12:49 today, after commit 557efc92. They add the step-9
  shallow-row plumbing: `gate_a_shallow` and `THRESHOLDS` → `thresholds_site_v1_2.json`. Another session made them;
  this task did not touch the file.
- HEAD's `readout.py` is the frozen `d9d1ee7e…`.
- The changed hunks are in `gate_a`, `gates_mode`, `replication_mode`, the docstring and `THRESHOLDS`. None is a
  function that `early_read.py` calls, and the dry run below reproduces the recorded pilot-2 validation exactly. The
  sha256 pin still fails, though.

What happens if nothing changes:
- `early_read.py` would return **INCOMPLETE** at it 3000 ("the frozen lines file does not validate").
- This watcher **refuses at start** with `EARLY_READ it=3000 verdict=REFUSED why=frozen_file:…` (rc 2). That is
  deliberate: it fails before the GPU is spent.
- `tests/unit/test_site_teacher_tools.py::test_early_line_frozen_file` fails for the same reason.

Two ways to resolve it (main's call, before launch):
- **(a) Keep `readout.py` at its frozen bytes** and move the step-9 shallow-gate code into a separate module. This
  leaves the pre-registration untouched. It is the recommended option.
- **(b) Re-freeze the early lines** with a recorded decision, as a new frozen file. `--freeze` refuses to overwrite
  an existing file. This watcher's `FROZEN_SHA256` constant would then need the new sha.

## Launch (after resolving the blocker; start before or right after `pipeline.py run --run A`)

Each watcher waits for `chain/A/pipeline_queue.log` to appear, so it can be started before the queue. Run one
background process per read iteration:

```
mkdir -p /home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher/results/step8

CUDA_VISIBLE_DEVICES= setsid nohup /home/nickmagus/krabby/isaac_venv/bin/python -B /home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher/scripts/early_watch.py --run A --spec /home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher/chain/pipeline_site.yaml --read-it 3000 > /home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher/results/step8/early_watch_3000.log 2>&1 < /dev/null &

CUDA_VISIBLE_DEVICES= setsid nohup /home/nickmagus/krabby/isaac_venv/bin/python -B /home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher/scripts/early_watch.py --run A --spec /home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher/chain/pipeline_site.yaml --read-it 6000 > /home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher/results/step8/early_watch_6000.log 2>&1 < /dev/null &
```

Check the first lines of each log right after launch. A live watcher prints `early_watch … start: … frozen OK`, then
`WAIT no queue log yet`. A refusal is one `EARLY_READ … verdict=REFUSED` line, and the process exits.

**Waiting on it.** Grep the log for its final sentinel, with a Monitor until-loop on the file rather than `pgrep` (see
the GPU-queue-chaining memory):

```
grep -m1 '^EARLY_READ it=3000 ' /home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher/results/step8/early_watch_3000.log
```

Expected timing: s1 → c6x is about 15000 its, roughly 9 h plus stage evals. The 3000 read lands about 1.8 h into
p2a, and the 6000 read about 3.7 h in (2.2 s/it at the pilot rate). `--max-wait-h` defaults to 72.

## Final sentinel (exactly one line, last in the log)

| line | meaning | rc |
|---|---|---|
| `EARLY_READ it=N verdict=STOP_AND_ASK json=<…/results/step8/early_N.json>` | B5 or the decision-4 NS line fired: record, notify, stop and ask. **The stage keeps running** (PLAN_rev1 A2-2: a kill loses it). | 0 |
| `… verdict=REPORT json=…` | The NS line is UNREADABLE or B5 is unreadable. Recorded and notified by name; neither a pass nor a fire. At 6000, an NS-only fire also reads as REPORT. | 0 |
| `… verdict=RECORD_NOTIFY json=…` | The stall monitor fired on trench or ledge_down, or T4 fell below its line. | 0 |
| `… verdict=OK json=…` | early_read's CONTINUE_RECORDED. | 0 |
| `… verdict=INCOMPLETE json=…` | early_read's own INCOMPLETE, e.g. the frozen file failed at read time. | 0 |
| `EARLY_READ it=N verdict=NOT_REACHED why=<…>` | The queue log showed the p2a stage ended (`GATE` / `HALT stage=p2a`, or a `STAGE` of a later stage), or the run `PARKED` / `END` / `STOPPED`, before the stage reached iteration N. One grace poll re-reads tfevents first. Also printed after 72 h. | 0 |
| `… verdict=REFUSED why=<…>` | The frozen file does not validate, the out file already exists, or another watcher holds the lock (`results/step8/.early_N.watch.lock`, an flock). | 2 |
| `… verdict=ERROR why=<…>` | early_read exited non-zero or wrote no output (see `early_N.read.log`). | 1 |

**Files written** (in `results/step8/`):
- `early_N.json` is early_read's own `--out`, unchanged.
- `early_N.watch.json` records the run dir, first step, progress, both frozen checks, the command, rc, the tool's
  raw `overall.action` and events, and the mapped verdict.
- `early_N.read.log` holds the read's stdout and stderr.

**The 6000 read.** The frozen `read_its` says 6000 is "the same computation … a REPORT only". So at 6000 a
STOP_AND_ASK raised **only** by the decision-4 NS line is written REPORT. B5 keeps STOP_AND_ASK, because PLAN_rev1
Step 8 says "At site iteration 3000 (and 6000) … One pre-registered line (B5) makes it a stop-and-ask". The raw
action is kept in the watch record. This mapping is the watcher's reading of the two documents (see open question 2).

## How it works

1. **Frozen check, at start and again right before the read.** All of these must hold:
   - `step8_early_lines.json` sha256 equals the pinned `3eef9e30…957`;
   - its `sha256["early_read.py"]` equals the tool on disk (`0df740ce…`, which matches);
   - its `tool` is that file;
   - N is one of its `read_its`;
   - `early_read.py --check-frozen` returns rc 0.
2. **Queue log.** The watcher reads `T4PIPE <KIND> run=A …` lines (`tp_lib.sentinel`), complete lines only. The run
   dir comes from the last `LIVE stage=p2a run_dir=…` of the current attempt. A later `STAGE stage=p2a` (a retry)
   clears it until that attempt's LIVE arrives. A `START` clears an earlier `PARKED` / `END` / `STOPPED`.
3. **tfevents progress.**
   - Tensorboard's `EventAccumulator` (readout's reader) is kept open, so each 60-s poll parses only the new records.
   - The first iteration is `early_read.first_step` (min step over `site_*`), taken from one full
     `readout.tf_scalars` read.
   - `n_its` = the lagging `site_metres/{trench,ledge_down}` step − first + 1.
   - The read starts at `n_its ≥ N + 10` while the stage is live, or at `n_its ≥ N` once it has ended.
   - A full `readout.tf_scalars` read re-confirms `n_its ≥ N` before the read.
4. **The read.** It runs as frozen, as a subprocess, with `CUDA_VISIBLE_DEVICES=""`:
   `early_read.py --run <dir> --read-it N --out results/step8/early_N.json`. early_read truncates to relative its
   < N, so later iterations never change it.

## Proof

**Dry run** (`early_watch.py --dry-run`, log `early_watch_dry/dry_run.log`, record
`early_watch_dry/early_2000.watch.json`). It runs the same follow / poll / read code on pilot-2, mapped as
`early_read.py --validate` maps it: read_it 2000, window [667, 1333), `--validation`. It is driven by a synthetic queue
log in `early_watch_dry/A/`:
- the log is absent for one poll;
- then START, c6x STAGE / LIVE / GATE and STAGE p2a appear;
- one poll later, p2a's LIVE appears with pilot-2's run dir.

Result:
- The poll found first 25992, n_its 2000; the full re-read agreed.
- The read took 18.2 s, rc 0.
- `EARLY_READ_DRY it=2000 verdict=STOP_AND_ASK … parity=PASS frozen=MISMATCH`. Parity means the dry read matches
  `results/stop1b/r6/early_line_validation.json` `reads.pilot2` exactly: FIRE, STOP_AND_ASK, and per-kind W / T /
  line / f / s / status with zero diffs.
- `frozen=MISMATCH` is the readout.py blocker above. The dry run reports it; it does not enforce it.

**Unit tests:** `tests/unit/test_site_teacher_early_watch.py`, 21 passed in 0.5 s. All use synthetic files only. They
cover:
- the parser: TP lines, tracebacks, first key wins, a partial trailing line;
- the fold: earlier stages, LIVE last wins, other run ignored, GATE / HALT / later-STAGE ends, PARKED / END /
  STOPPED, retry after START, park before p2a;
- `decide`: margin, ended-but-reached, grace, NOT_REACHED;
- the lagging tag;
- incremental tfevents written with tensorboard's RecordWriter, including a partial tail record and agreement with
  the full reader;
- `follow` end to end: read at the first poll past N + margin, NOT_REACHED after a live-kill HALT with exactly one
  grace poll, launched late on a gated stage, max-wait;
- the verdict mapping, including the 6000 downgrade and B5 kept;
- the final-line format;
- the frozen checks, including a tampered copy refused;
- the spec qlog path;
- the flock;
- the source rules: no pgrep, kill, signal, `pipeline.py` or Isaac.

**Live refusal probe** (out in the scratchpad): `--run A --spec chain/pipeline_site.yaml --read-it 3000` printed
`verdict=REFUSED why=frozen_file:…readout.py…` and returned rc 2.

## Open questions

1. The readout.py freeze conflict above, which must be resolved before launch.
2. The 6000 mapping: is B5 binding at 6000 (PLAN_rev1) while the NS line is only a report there (the frozen
   `read_its`)? If the whole 6000 read should be report-only, every 6000 STOP_AND_ASK becomes REPORT. That is one line
   in `map_verdict`.
3. A watcher exits NOT_REACHED when the queue parks before p2a, for example after a HALT at an earlier stage. After a
   `continue`, relaunch it with the same command. The out file does not exist yet, so it starts cleanly.

## Fix round (2026-10-30): CHECK.md B1 resolved -- the frozen early line validates again

The blocker above is gone. Option (a) was taken (the frozen file may not be edited): `scripts/readout.py` is back at
its frozen bytes (sha256 `d9d1ee7e1791…` = HEAD 557efc92 = `step8_early_lines.json`'s pin) and the step-9 shallow
gate moved to `scripts/readout_v1_2.py` (see `shallow_gate.md` "Fix round"). `step8_early_lines.json`
(`3eef9e30…`), `early_read.py` (`0df740ce…`) and `early_watch.py` (`fdf1389d…`, `FROZEN_SHA256` unchanged) are
untouched; nothing was re-frozen.

- `early_read.py --check-frozen`: rc 0, `problems []`.
- Live refusal probe re-run (`--run A --spec chain/pipeline_site.yaml --read-it 3000 --poll-s 1 --max-wait-h 0.0005`,
  `--out` in the scratchpad): start line says `frozen OK (sha256 3eef9e309aaa, tool 0df740ce8174)`, then
  `EARLY_READ it=3000 verdict=NOT_REACHED why=max_wait_0.0_h_elapsed;_last:_no_queue_log_yet`, rc 0 -- no longer
  REFUSED. chain/A was not written (no queue log created).
- Dry run re-run: `EARLY_READ_DRY it=2000 verdict=STOP_AND_ASK … parity=PASS frozen=OK` (log
  `early_watch_dry/dry_run_fix_round.log`; `early_2000.json` / `.watch.json` / `.read.log` rewritten by it;
  the earlier `dry_run.log` with `frozen=MISMATCH` is kept as the pre-fix record).
- `tests/unit/test_site_teacher_tools.py` + `tests/unit/test_site_teacher_early_watch.py`: 117 passed, 0 failed
  (`test_early_line_frozen_file` passes again).

The launch commands above stand as written. Precondition "frozen before step 8 launches" is met as the tree stands;
keep readout.py's bytes unchanged until the 6000 read is done (any edit re-breaks the pin).
