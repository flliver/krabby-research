"""PROBE K helper: print tfevents scalar tags matching comma-separated patterns (first, last-100 mean, all mean).

Usage: python stand_tags.py <run_dir> <pat1,pat2,...>
"""
import statistics
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    ea = EventAccumulator(sys.argv[1], size_guidance={"scalars": 0})
    ea.Reload()
    pats = sys.argv[2].split(",")
    for t in sorted(ea.Tags()["scalars"]):
        if any(p in t for p in pats):
            ev = ea.Scalars(t)
            v = [e.value for e in ev]
            print(f"{t:72s} n={len(v):5d} steps={ev[0].step}-{ev[-1].step} first={v[0]:.4g} "
                  f"last100={statistics.fmean(v[-100:]):.4g} all={statistics.fmean(v):.4g}")


if __name__ == "__main__":
    main()
