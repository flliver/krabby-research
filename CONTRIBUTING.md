# Contributing: branches and pull requests

How changes reach `main`, for people and for their coding agents. If you use an
agent, point it at this file. The model is trunk-based development with
[short-lived feature branches](https://trunkbaseddevelopment.com/short-lived-feature-branches/).

## Agreed rules

- **Small, frequent, independent PRs.** One change gets one branch and one PR,
  cut from a freshly fetched `main`. It merges on its own and leaves `main` working.
- **About a day or two of one developer's work.** That is how you scope a change
  before you start. It is not a cutoff: a branch that runs over still finishes what
  it set out to do. Work that won't fit becomes several PRs.
- **No new scope on an open branch.** Anything you find along the way goes on a
  new branch, or in a note for later.
- **One developer per branch.** A developer and their own agents count as one.
- **Merge `main` into your branch** (at least daily and before the PR) and never
  merge one feature branch into another. A branch merges into `main` once, to close it.
- **CI is the gate.** Unit tests and Firmware tests must be green on the PR
  before it merges (Fleet CI is advisory). Whoever breaks `main` fixes it; see
  [docs/CI-FAILURES.md](docs/CI-FAILURES.md).
- **The author reviews and merges their own PR.** No second human reviewer is
  required. The description says what changed, why, and how it was checked.
- **Delete the branch after it merges.**

## Bigger changes

- **Unfinished work lands behind a flag that is off by default**, so every merge
  leaves `main` working. Say when the flag can be removed.
- **Replacing something in use:** put an interface over the old code, build the
  new code behind it over several PRs, switch, then delete the old code.

## Recommended: AI-led review

Not part of the agreed rules; a suggestion for keeping review fast when agents
write most of the code ([continuous review](https://trunkbaseddevelopment.com/continuous-review/)).

- Before merging, have an agent that **did not write the change** review the PR,
  given the diff and the PR description, not the authoring session's reasoning.
- It reports **concrete defects only**: what is wrong, where, and what shows it.
  No style or naming opinions, and no asks for work the PR didn't scope.
- The author fixes the defects, then reviews the intent and the decisions, and
  settles any disagreement with the reviewer. It adds no human approval step.
- It doesn't replace CI or tests.
