"""
route_demo.py - live demo: what our tool would say for REAL failures from our data.

It trains the same model as rank_fixers.py (from candidates.csv, takes seconds),
then picks real test failures the model has never seen and prints, for each one,
the message our GitHub App would post: failure type, who to notify, the evidence,
and a backup. Then it reveals who REALLY fixed it.

Developer emails are hidden by default (they are real people). Use --show-emails to see them.

Run:  python3 route_demo.py                      # 3 random push failures from the test set
      python3 route_demo.py --pick someone-else  # only failures fixed by someone else (hardest)
      python3 route_demo.py --pick wins          # someone else fixed it AND the tool ranked them first
      python3 route_demo.py --seed 7             # other random examples
      python3 route_demo.py --run 123456         # one specific failed run id
"""
import argparse
import random

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=3)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--run", type=int, default=None)
ap.add_argument("--pick", choices=["random", "someone-else", "wins"], default="random")
ap.add_argument("--show-emails", action="store_true")
A = ap.parse_args()

NOT_ROUTED = {"infrastructure", "dependency", "flaky"}
ACTION = {"infrastructure": "not caused by code: re-run it; if it repeats, the workflow maintainer checks it",
          "dependency": "a package failed to install: the workflow maintainer checks it",
          "flaky": "the same commit passed on a re-run: likely flaky, no one is notified"}
FEATURES = ["is_culprit", "breaking_share", "file_commits_90d", "repo_commits_90d",
            "days_since_active", "past_fixes"]
df = pd.read_csv("candidates.csv", parse_dates=["fail_time"])
ep = pd.read_csv("episodes.csv").set_index("fail_run_id")

# same split as rank_fixers.py: earliest 70% of each repository trains, latest 30% tests
order = df.drop_duplicates("episode")[["repository", "episode", "fail_time"]].sort_values("fail_time")
order["rank"] = order.groupby("repository").cumcount()
order["n"] = order.groupby("repository")["episode"].transform("count")
test_eps = set(order[order["rank"] >= (order["n"] * 0.7).astype(int)]["episode"])
train = df[~df.episode.isin(test_eps)]
scaler = StandardScaler().fit(train[FEATURES])
model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
model.fit(scaler.transform(train[FEATURES]), train["is_fixer"])
df["score"] = model.predict_proba(scaler.transform(df[FEATURES]))[:, 1]

if A.run:
    picks = [A.run]
else:
    def top_is_fixer(e):
        g = df[df.episode == e]
        return g.is_fixer.sum() > 0 and g.sort_values("score", ascending=False).is_fixer.iloc[0] == 1
    pool = [e for e in test_eps if e in ep.index and ep.loc[e, "event"] == "push"
            and ep.loc[e, "failure_type"] not in NOT_ROUTED]
    if A.pick in ("someone-else", "wins"):
        pool = [e for e in pool if ep.loc[e, "fixer_relation"] == "someone else"]
    if A.pick == "wins":
        pool = [e for e in pool if top_is_fixer(e)]
    pool.sort()
    random.Random(A.seed).shuffle(pool)
    picks = pool[:A.n]

for e in picks:
    g = df[df.episode == e].sort_values("score", ascending=False).reset_index(drop=True)
    x = ep.loc[e]
    names = {}
    for c in g.candidate:
        names[c] = c if A.show_emails else f"Developer {chr(65 + len(names))}"

    def evidence(r):
        bits = []
        if r.is_culprit:
            bits.append("wrote the commit that failed")
        elif r.breaking_share > 0:
            bits.append(f"wrote {r.breaking_share:.0%} of the breaking commits")
        if r.past_fixes:
            bits.append(f"fixed {int(r.past_fixes)} earlier failures here")
        if r.file_commits_90d:
            bits.append(f"{int(r.file_commits_90d)} commits to these files in 90 days")
        if r.days_since_active < 365:
            d = round(r.days_since_active)
            bits.append("active today" if d == 0 else f"last active {d} day{'s' if d != 1 else ''} ago")
        return "; ".join(bits) or "active in the repository"

    print("=" * 78)
    print(f"CI failure in {x.repository}  ({x.event} to '{x.branch}')")
    print(f"  https://github.com/{x.repository}/actions/runs/{e}")
    print(f"  Failure type: {x.failure_type}")
    print("-" * 78)
    if x.failure_type in NOT_ROUTED:
        print("  WHAT OUR TOOL WOULD POST:")
        print(f"  Stage 1: {x.failure_type} failure -> NOT routed to a developer")
        print(f"     {ACTION[x.failure_type]}")
        continue
    print("  WHAT OUR TOOL WOULD POST:")
    print(f"  Suggested responder: {names[g.candidate[0]]}  (score {g.score[0]:.2f})")
    print(f"     why: {evidence(g.iloc[0])}")
    if len(g) > 1:
        print(f"  Backup: {names[g.candidate[1]]}  (score {g.score[1]:.2f})")
        print(f"     why: {evidence(g.iloc[1])}")
    print("-" * 78)
    fixer = g[g.is_fixer == 1]
    if fixer.empty:
        print("  WHAT REALLY HAPPENED: the fixer was not among our candidates (a miss).")
    else:
        pos = fixer.index[0] + 1
        verdict = "the tool's first pick ✔" if pos == 1 else f"ranked #{pos} by the tool"
        culprit = g[g.is_culprit == 1]
        broke = names[culprit.candidate.iloc[0]] if not culprit.empty else "someone outside the list"
        print(f"  WHAT REALLY HAPPENED: {broke} broke it; {names[fixer.candidate.iloc[0]]} fixed it "
              f"after {x.hours_to_fix} hours  ->  {verdict}")
print("=" * 78)
