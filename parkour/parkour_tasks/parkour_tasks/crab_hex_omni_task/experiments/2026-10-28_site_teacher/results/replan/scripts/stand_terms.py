"""PROBE K helper: list every reward term (name, weight, func, key params, line) in an env.yaml dump.

Usage: python stand_terms.py <env.yaml> [<env.yaml> ...]
Prints a table per file; nonzero weights only unless ALL=1.
"""
import os
import re
import sys

import yaml


class L(yaml.SafeLoader):
    pass


def _any(loader, suffix, node):
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    return loader.construct_scalar(node)


L.add_multi_constructor("tag:yaml.org,2002:python/", _any)
L.add_multi_constructor("!", _any)


def term_lines(path):
    """name -> line number of the term key under 'rewards:' (2-space indent)."""
    out, inside = {}, False
    with open(path) as fh:
        for i, line in enumerate(fh, 1):
            if line.startswith("rewards:"):
                inside = True
                continue
            if inside:
                if line and not line.startswith(" "):
                    break
                m = re.match(r"^  ([A-Za-z0-9_]+):\s*$", line)
                if m:
                    out[m.group(1)] = i
    return out


def main():
    show_all = os.environ.get("ALL") == "1"
    for p in sys.argv[1:]:
        d = yaml.load(open(p), Loader=L)
        rew = d["rewards"]
        lines = term_lines(p)
        print(f"== {p}")
        for name, t in rew.items():
            if not isinstance(t, dict):
                continue
            w = t.get("weight")
            if not show_all and (w is None or float(w) == 0.0):
                continue
            params = t.get("params") or {}
            short = {k: v for k, v in params.items()
                     if not isinstance(v, dict)}
            print(f"{lines.get(name, '?'):>5}  {name:42s} w={w!s:>10}  {t.get('func')}  {short}")


if __name__ == "__main__":
    main()
