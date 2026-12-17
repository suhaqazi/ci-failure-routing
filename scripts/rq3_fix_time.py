"""
rq3_fix_time.py - RQ3 on Dr. Ghaleb's collection: how much longer do fixes take when someone
other than the culprit fixes the failure? (an estimate of the delay routing could cut)

Same episodes as rq1_prof.py: one per failing streak, fixed by a NEW commit, both authors known
humans (bots, reruns of the same commit and unknown authors left out).
TIME TO FIX = fixing run start - first failed run start, in hours.

Prints, for push and pull_request separately:
  1. fix time when the culprit fixed it vs when someone else did (count, median, quartiles)
  2. Mann-Whitney U test: is the difference real? (suits skewed times) + effect size
  3. the same comparison inside each repository (removes "some projects are just slower")
  4. a rough estimate of the delay routing could cut

Run:  python3 scripts/rq3_fix_time.py ~/Downloads/ci-data/prof
"""
import csv
import os
import statistics
import sys
from collections import defaultdict
from datetime import datetime

from scipy.stats import mannwhitneyu, wilcoxon

DATA = sys.argv[1] if len(sys.argv) > 1 else "."
csv.field_size_limit(10**8)
RECALL_AT_1_PUSH = 0.57      # our model on pushes (RQ2, sample)


def read(path):
    with open(os.path.join(DATA, path), encoding="utf-8", errors="replace", newline="") as f:
        return list(csv.DictReader(f))


def person(c):
    if not c:
        return None
    if c.get("author_type") == "Bot" or c.get("author_login", "").endswith("[bot]"):
        return "BOT"
    return c.get("author_id") or c.get("author_email_hash") or None


def t(s):
    return datetime.fromisoformat(s.replace("Z", "").replace("T", " "))


runs = read("sample_k50/runs.csv")
authors = {(c["repository"], c["sha"]): c for c in read("commits/commits.csv")}
first = {}
for r in runs:
    key = (r["repository"], r["fix_run_id"])
    if key not in first or r["started_at"] < first[key]["started_at"]:
        first[key] = r

kept = []
for e in first.values():
    if e["fix_same_commit"].lower() == "true" or e["fix_sha"] == e["head_sha"]:
        continue
    a = person(authors.get((e["repository"], e["head_sha"])))
    b = person(authors.get((e["repository"], e["fix_sha"])))
    if a is None or b is None or "BOT" in (a, b):
        continue
    hours = (t(e["fix_started_at"]) - t(e["started_at"])).total_seconds() / 3600
    if hours > 0:
        kept.append({"event": e["event"], "self": a == b, "h": hours, "repo": e["repository"]})


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


print(f"Episodes used: {len(kept)} (same filters as RQ1)\n")
for ev in ("push", "pull_request"):
    g = [k for k in kept if k["event"] == ev]
    s = [k["h"] for k in g if k["self"]]
    o = [k["h"] for k in g if not k["self"]]
    if not s or not o:
        continue
    print(f"=== {ev} ===")
    print(f"  {'fixed by':16s}{'failures':>9s}{'median h':>10s}{'25%':>8s}{'75%':>8s}")
    for name, xs in (("the culprit", s), ("someone else", o)):
        print(f"  {name:16s}{len(xs):9d}{statistics.median(xs):10.1f}{q(xs, .25):8.1f}{q(xs, .75):8.1f}")
    U, p = mannwhitneyu(o, s, alternative="two-sided")
    r = 1 - 2 * U / (len(o) * len(s))          # rank-biserial; negative = someone-else slower
    print(f"  Mann-Whitney U p = {p:.2g}   effect size (rank-biserial) = {-r:+.2f}"
          f"   (+ means someone-else fixes take longer)")

    # inside each repository: repos with at least 3 failures of each kind
    by = defaultdict(lambda: ([], []))
    for k in g:
        by[k["repo"]][0 if k["self"] else 1].append(k["h"])
    diffs = [statistics.median(b) - statistics.median(a) for a, b in by.values() if len(a) >= 3 and len(b) >= 3]
    if len(diffs) >= 10:
        slower = sum(d > 0 for d in diffs)
        w = wilcoxon(diffs)
        print(f"  Within repositories ({len(diffs)} repos with >= 3 of each): someone-else fixes slower in "
              f"{slower} of {len(diffs)} ({slower / len(diffs):.0%}); median difference "
              f"{statistics.median(diffs):+.1f} h; Wilcoxon p = {w.pvalue:.2g}")
    extra = statistics.median(o) - statistics.median(s)
    share = len(o) / len(g)
    print(f"  Extra median delay when someone else fixes: {extra:+.1f} h; share fixed by someone else: {share:.0%}")
    if ev == "push" and extra > 0:
        print(f"  Rough estimate: if routing removed that extra delay whenever the model's first pick is right "
              f"({RECALL_AT_1_PUSH:.0%} on pushes), about {extra * RECALL_AT_1_PUSH:.1f} h saved per push failure "
              f"fixed by someone else, or {extra * RECALL_AT_1_PUSH * share:.1f} h averaged over all push failures.")
    print()
print("Caveat: an estimate, not a measurement. Failures fixed by someone else may also be harder,"
      " and we do not know when people noticed them.")
