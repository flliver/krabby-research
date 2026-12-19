# Contributing: branches and pull requests

How changes reach `main`, for people and for their coding agents. If you use an
agent, point it at this file. The model is trunk-based development with
[short-lived feature branches](https://trunkbaseddevelopment.com/short-lived-feature-branches/).

## Branches and PRs

- **Small, frequent, independent PRs.** Each merges on its own and leaves `main` working.
- **A branch merges within a day or two of being cut,** review wait included. Count
  calendar time, not how long the change would take to write by hand. Scope a
  branch before you start to one piece a reviewer can check on its own: a module,
  a tool, a panel. That is a target, not a cutoff: a branch that runs over still
  finishes what it set out to do. Work that won't fit becomes several PRs, landed
  one after another.
- **CI is the gate for a working `main`.** The `Unit tests` and `Firmware tests`
  workflows (each runs a job named `test`) must be green on the PR before it
  merges. Fleet CI, including its own `Unit tests` job, is advisory. Whoever
  breaks `main` fixes it, with a PR like any other change; see
  [docs/CI-FAILURES.md](docs/CI-FAILURES.md).
- **The author reviews and merges their own PR.** No second human reviewer is required.
- **One change, one branch, one PR**, cut from a freshly fetched `main`, with one
  developer (and their own agents) writing to it.
- **Avoid scope creep on an open branch.** What the change needs in order to work
  is part of it; say so in the PR. If a fix it needs is useful on its own, land
  that first as its own PR and merge `main` in. Other work you find along the way
  goes on a new branch, or in a note for later.
- **Merge `main` into your branch** before the PR, and never merge one feature
  branch into another. A branch merges into `main` once, to close it.
  (`release/*` branches follow [docs/PUBLISHING.md](docs/PUBLISHING.md) instead.)
- **The PR description says** what changed, why, and how it was checked.
- **Delete the branch after it merges.**

## Tests

CI time and flaky tests cost everyone, so a change adds the tests that guard
what it promises, and no more.

- **Test behavior through the public interface,** about one test per thing the
  change promises (a rule, an acceptance check). Extend or parametrize an
  existing test before adding one.
- **Safety behavior a change touches** (stops, latches, limits, watchdogs, auth,
  data loss) always counts as something it promises, edge cases included.
- **A bug fix gets a regression test** only when no existing test or check
  would fail if the bug came back.
- **No tests for** config, docs or simple glue, or for what a type checker or a
  linter catches or what breaks loudly on any run.
- **Keep `tests/unit/` fast.** Call logic directly rather than through a started
  process or real waits. A test that needs a real process, a signal or
  wall-clock timing covers one behavior; its edge cases go in direct tests.
  Of the Python tests, only `tests/unit/` gates a merge, so one CI can run
  stays there. The firmware coverage gate still applies.
- **A PR that adds more tests than the things it promises** says why in its
  description. These rules are for new tests. They are no reason to delete,
  skip or loosen an existing test; that needs a plan that says so.

## Bigger changes

- **Unfinished work lands behind a flag that is off by default**, so every merge
  leaves `main` working. Say when the flag can be removed.
- **Replacing something in use:** put an interface over the old code, build the
  new code behind it over several PRs, switch, then delete the old code.
- **Long training runs:** a branch may stay open while it waits on GPU time.
  Time spent waiting on a run doesn't count toward the day or two, and the branch
  takes no new work while it waits. Merge `main` in as usual.

## AI-led review

This keeps review fast when agents write most of the code
([continuous review](https://trunkbaseddevelopment.com/continuous-review/)).

- Before merging, have an agent that **did not write the change** review the PR,
  given the diff and the PR description, not the authoring session's reasoning.
- It reports **concrete defects only**: what is wrong, where, and what shows it.
  No style or naming opinions, and no asks for work the PR didn't scope.
- The author fixes the defects, then reviews the intent and the decisions, and
  settles any disagreement with the reviewer. It adds no human approval step.
- It doesn't replace CI or tests.

## Experiment records

A failed or abandoned run's code often never merges, so without a record nobody
knows it was tried. When a training run, sweep or eval ends, kept or not, land a short
record on `main`: the question, what ran (commit, config, command), the result,
and what not to repeat. Use the
task's `experiments/` folder ([docs/FOLDER_LAYOUT.md](docs/FOLDER_LAYOUT.md#experiments-and-the-keep-set)).
