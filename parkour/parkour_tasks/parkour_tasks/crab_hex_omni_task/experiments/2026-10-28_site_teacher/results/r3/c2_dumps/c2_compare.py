"""Compare C2 dumps new vs premove; print a JSON summary + diffs."""
import difflib
import hashlib
import json
import re
from pathlib import Path

import yaml

W = "/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras"
X = "/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/premove"
D = Path(W) / "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher/results/r3/c2_dumps"
names = ["pilot"] + [f"chainA_{s}" for s in ("s1", "c4", "c5", "c6", "c6x", "p2a", "p3a", "p3b")] + ["tstar_field_hard_es1"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def knob_lines(log):
    p = D / "logs" / log
    if not p.is_file():
        return None
    return [l for l in p.read_text(errors="replace").splitlines() if l.startswith("[KNOB]") or "[KNOB]" in l[:40]]


def probes(env_text, agent_text):
    env = yaml.unsafe_load(env_text)  # dump_yaml writes python/tuple tags; files are this check's own dumps
    obs = env.get("observations") or {}
    groups = sorted(k for k, v in obs.items() if isinstance(v, dict))
    funcs = sorted(set(re.findall(r"function: (\S*site_terrain\S*)", env_text)))
    mitl = re.findall(r"max_init_terrain_level: (\S+)", env_text)
    return {
        "obs_groups": groups,
        "critic_group": "critic" in obs,
        "site_slack_attrs": len(re.findall(r"site_slack_\w*", env_text)),
        "site_promote_rule_attrs": len(re.findall(r"site_promote_rule", env_text)),
        "site_terrain_functions": funcs,
        "b4_functions": len(re.findall(r"site_terrain_b4|_b4\b", env_text)),
        "max_init_terrain_level": sorted(set(mitl)),
        "agent_critic_obs": len(re.findall(r"critic_obs\b|critic_obs:", agent_text)),
        "agent_critic_obs_any": sorted(set(re.findall(r"\w*critic_obs\w*", agent_text))),
    }


rows = {}
diffs = {}
for n in names:
    r = {}
    for f in ("env.yaml", "agent.yaml"):
        a, b = D / "new" / n / f, D / "premove" / n / f
        if not (a.is_file() and b.is_file()):
            r[f] = {"missing": [str(p) for p in (a, b) if not p.is_file()]}
            continue
        ab, bb = a.read_bytes(), b.read_bytes()
        bnorm = bb.replace(X.encode(), W.encode())
        r[f] = {"bytes_new": len(ab), "bytes_premove": len(bb), "sha_new": sha(ab)[:16], "sha_premove": sha(bb)[:16],
                "identical_raw": ab == bb, "premove_has_export_path": X.encode() in bb,
                "new_has_export_path": X.encode() in ab, "identical_normalised": ab == bnorm,
                "lines": ab.count(b"\n")}
        if ab != bnorm:
            diffs[f"{n}/{f}"] = list(difflib.unified_diff(bnorm.decode().splitlines(), ab.decode().splitlines(),
                                                           "premove(normalised)", "new", n=1, lineterm=""))[:200]
    try:
        r["probes_new"] = probes((D / "new" / n / "env.yaml").read_text(), (D / "new" / n / "agent.yaml").read_text())
        r["probes_premove"] = probes((D / "premove" / n / "env.yaml").read_text(),
                                     (D / "premove" / n / "agent.yaml").read_text())
    except Exception as exc:  # noqa: BLE001
        r["probes_error"] = repr(exc)
    mn, mp = (json.loads((D / t / n / "meta.json").read_text()) if (D / t / n / "meta.json").is_file() else None
              for t in ("new", "premove"))
    if mn and mp:
        r["environ_at_build_equal"] = mn["environ_at_build"] == mp["environ_at_build"]
        normp = {k: v.replace(X, W) for k, v in mp["environ_at_build"].items()}
        r["environ_at_build_equal_normalised"] = mn["environ_at_build"] == normp
        r["environ_at_build_diff_raw"] = sorted(k for k in set(mn["environ_at_build"]) | set(mp["environ_at_build"])
                                                if mn["environ_at_build"].get(k) != mp["environ_at_build"].get(k))
        r["tasks"] = [mn["task"], mp["task"]]
        r["n_krabby_at_build"] = len(mn["environ_at_build"])
        r["environ_at_start_equal"] = mn["environ_at_start"] == mp["environ_at_start"]
        r["roots"] = [mn["root"], mp["root"]]
        r["modules_outside_root"] = [mn["modules_outside_root"], mp["modules_outside_root"]]
        r["n_checkout_modules"] = [mn["n_checkout_modules"], mp["n_checkout_modules"]]
        r["sample_modules"] = [mn["sample_modules"], mp["sample_modules"]]
        if "eval" in mn:
            r["eval_meta_equal"] = mn["eval"] == mp["eval"]
            r["eval_new"] = mn["eval"]
    kn, kp = knob_lines(f"new_{n}.log"), knob_lines(f"premove_{n}.log")
    r["knob_lines_equal"] = kn == kp
    if kn != kp:
        r["knob_lines"] = {"new": kn, "premove": kp}
    rows[n] = r
json.dump({"rows": rows, "diffs": diffs}, open(D / "compare.json", "w"), indent=1, sort_keys=True)
for n, r in rows.items():
    e, a = r.get("env.yaml", {}), r.get("agent.yaml", {})
    print(n, "env raw", e.get("identical_raw"), "norm", e.get("identical_normalised"), "| agent raw",
          a.get("identical_raw"), "norm", a.get("identical_normalised"), "| environ", r.get("environ_at_build_equal"),
          r.get("environ_at_build_equal_normalised"), r.get("environ_at_build_diff_raw"),
          "| knob", r.get("knob_lines_equal"))
print("ndiffs", len(diffs))
