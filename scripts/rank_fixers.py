"""
rank_fixers.py - RQ2 on our sample: for each failure, rank the developers who could
                 fix it, and check whether the real fixer comes first.

INPUT  episodes.csv (from build_episodes.py) and the clones/ folder
UNIT   one row per (episode, candidate developer); label is_fixer = 1 for the real fixer
USES   only episodes fixed by a human with a new commit (the ones with a known answer)

Candidates for an episode (everything known at the moment of failure)
  - authors of the commits since the last green run (the breaking commits)
  - the top 3 people who changed the same files in the 90 days before the failure
  - the top 3 most active people in the repository in those 90 days

Features per candidate
  is_culprit            wrote the commit that failed
  breaking_share        share of the breaking commits they wrote
  file_commits_90d      their commits to the changed files in the last 90 days
  repo_commits_90d      their commits anywhere in the repository in the last 90 days
  days_since_active     days since their last commit before the failure
  past_fixes            failures in this repo they fixed before this one

Compared methods
  Baselines: culprit only | most commits to the changed files | most active in repo
  Model:     logistic regression on the features (scikit-learn)
Split: per repository, earliest 70% of episodes train, latest 30% test (no peeking at the future).
Metrics: top-1, top-3, MRR, coverage; push and pull_request reported apart.

Run:  pip3 install scikit-learn pandas
      python3 rank_fixers.py
"""
import csv
import os
import subprocess
from collections import defaultdict

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

DAY = 86400
BOTS = ("[bot]", "dependabot", "renovate", "github-actions", "noreply@github.com")
FEATURES = ["is_culprit", "breaking_share", "file_commits_90d", "repo_commits_90d",
            "days_since_active", "past_fixes"]


def git(d, *a):
    return subprocess.run(["git", "-C", d, *a], capture_output=True, text=True).stdout


def bot(e):
    return any(b in e for b in BOTS)


ep = pd.read_csv("episodes.csv", parse_dates=["fail_time"])
ep = ep[ep["fixer_relation"].isin(["culprit", "someone else"])].sort_values("fail_time")
print(f"Episodes with a known human fixer: {len(ep)} in {ep.repository.nunique()} repositories")

rows = []
for repo, g in ep.groupby("repository"):
    d = os.path.join("clones", repo.replace("/", "__"))
    # whole history once: (time, author) for activity features
    hist = [l.split("|") for l in git(d, "log", "--all", "--format=%ct|%ae").splitlines() if "|" in l]
    hist = [(int(t), a.lower()) for t, a in hist if not bot(a.lower())]
    fixes_so_far = defaultdict(int)
    for _, x in g.iterrows():
        t_fail = int(x.fail_time.timestamp())
        since = t_fail - 90 * DAY
        good, bad = x.last_green_sha, x.bad_sha
        rng = f"{good}..{bad}" if isinstance(good, str) and good != bad else bad
        breaking = [a.lower() for a in git(d, "log", "--format=%ae", rng, "-n", "50").splitlines()]
        breaking = [a for a in breaking if not bot(a)] or [x.culprit]
        files = git(d, "diff", "--name-only", good, bad).split() if isinstance(good, str) else \
            git(d, "show", "--name-only", "--format=", bad).split()
        files = files[:50]
        file_auth = defaultdict(int)
        if files:
            for a in git(d, "log", "--all", f"--since={since}", f"--until={t_fail}", "--format=%ae",
                         "--", *files).splitlines():
                if not bot(a.lower()):
                    file_auth[a.lower()] += 1
        repo_auth, last_seen = defaultdict(int), {}
        for t, a in hist:
            if t < t_fail:
                last_seen[a] = max(last_seen.get(a, 0), t)
                if t >= since:
                    repo_auth[a] += 1
        cands = set(breaking)
        cands |= {a for a, _ in sorted(file_auth.items(), key=lambda kv: -kv[1])[:3]}
        cands |= {a for a, _ in sorted(repo_auth.items(), key=lambda kv: -kv[1])[:3]}
        for c in cands:
            rows.append({
                "repository": repo, "episode": x.fail_run_id, "event": x.event, "fail_time": x.fail_time,
                "candidate": c, "is_fixer": int(c == x.fixer),
                "is_culprit": int(c == x.culprit),
                "breaking_share": breaking.count(c) / len(breaking),
                "file_commits_90d": file_auth.get(c, 0),
                "repo_commits_90d": repo_auth.get(c, 0),
                "days_since_active": min((t_fail - last_seen[c]) / DAY, 365) if c in last_seen else 365,
                "past_fixes": fixes_so_far[c],
            })
        fixes_so_far[x.fixer] += 1
    print(f"  {repo}: {len(g)} episodes", flush=True)

df = pd.DataFrame(rows)
df.to_csv("candidates.csv", index=False)

# ---- chronological split per repository: earliest 70% train, latest 30% test ----
order = df.drop_duplicates("episode")[["repository", "episode", "fail_time"]].sort_values("fail_time")
order["rank"] = order.groupby("repository").cumcount()
order["n"] = order.groupby("repository")["episode"].transform("count")
test_eps = set(order[order["rank"] >= (order["n"] * 0.7).astype(int)]["episode"])
df["test"] = df["episode"].isin(test_eps)
train, test = df[~df.test], df[df.test].copy()

scaler = StandardScaler().fit(train[FEATURES])
model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
model.fit(scaler.transform(train[FEATURES]), train["is_fixer"])
test["model"] = model.predict_proba(scaler.transform(test[FEATURES]))[:, 1]
test["culprit_only"] = test["is_culprit"] + 1e-6 * test["breaking_share"]
test["file_owner"] = test["file_commits_90d"]
test["most_active"] = test["repo_commits_90d"]


def evaluate(t, score):
    top1 = top3 = mrr = cov = 0
    eps = t.groupby("episode")
    for _, g in eps:
        if g["is_fixer"].sum() == 0:
            continue                           # fixer was not among the candidates
        cov += 1
        ranked = g.sort_values(score, ascending=False).reset_index(drop=True)
        pos = ranked.index[ranked["is_fixer"] == 1][0] + 1
        top1 += pos == 1
        top3 += pos <= 3
        mrr += 1 / pos
    n = len(eps)
    return top1 / n, top3 / n, mrr / n, cov / n


print(f"\nTrain: {train.episode.nunique()} episodes | Test: {test.episode.nunique()} episodes "
      f"(latest 30% of each repository)")
for ev in ("push", "pull_request", "all"):
    t = test if ev == "all" else test[test.event == ev]
    if t.empty:
        continue
    print(f"\n  {ev} ({t.episode.nunique()} test episodes)      top-1   top-3    MRR   coverage")
    for name, col in [("Baseline: culprit only", "culprit_only"),
                      ("Baseline: most commits to files", "file_owner"),
                      ("Baseline: most active in repo", "most_active"),
                      ("Model: logistic regression", "model")]:
        a, b, c, d = evaluate(t, col)
        print(f"    {name:33s} {a:6.0%} {b:7.0%} {c:6.2f} {d:9.0%}")

print("\nModel weights (positive = makes someone more likely to be the fixer):")
for f, w in sorted(zip(FEATURES, model.coef_[0]), key=lambda kv: -abs(kv[1])):
    print(f"  {f:20s} {w:+.2f}")
print("\nSaved candidates.csv")
