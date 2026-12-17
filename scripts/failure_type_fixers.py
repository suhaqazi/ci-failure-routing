"""
failure_type_fixers.py - RQ1 by failure type (our 13-repository sample): for test, build, lint and
environmental failures, how often does the person who broke it fix it, and how long does it take?

Uses data/sample/episodes.csv (from build_episodes.py). Only episodes fixed by a person with a new
commit, and only those whose failed job has a failure type (logs exist only for the last weeks).
Run from the repository folder:  python3 scripts/failure_type_fixers.py
"""
import pandas as pd

ep = pd.read_csv("data/sample/episodes.csv")
k = ep[ep["fixer_relation"].isin(["culprit", "someone else"])].copy()
print(f"Episodes fixed by a person with a new commit: {len(k)}")
k = k[k["failure_type"] != "not labelled"]
print(f"... of which have a failure type: {len(k)}\n")
k["type"] = k["failure_type"].replace({"infrastructure": "environmental", "dependency": "environmental",
                                       "flaky": "environmental"})
order = ["code:test", "code:build", "code:lint", "environmental", "unknown"]
print(f"{'failure type':15s}{'episodes':>9s}{'same person':>13s}{'someone else':>14s}{'median h':>10s}"
      f"{'push':>6s}{'PR':>5s}")
for t in order:
    g = k[k["type"] == t]
    if g.empty:
        continue
    other = (g["fixer_relation"] == "someone else").sum()
    print(f"{t:15s}{len(g):9d}{len(g) - other:7d} ({(len(g) - other) / len(g):4.0%}){other:7d} ({other / len(g):4.0%})"
          f"{g['hours_to_fix'].median():10.1f}{(g['event'] == 'push').sum():6d}{(g['event'] == 'pull_request').sum():5d}")
print("\nSmall counts: read as a first indication, not a result. Environmental = infrastructure + dependency.")
