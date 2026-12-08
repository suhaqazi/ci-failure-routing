"""
rq1_prof.py - RQ1 on Dr. Ghaleb's collection: who fixes a broken build?

EPISODE  = a failing streak: the first failed run before a fixing run (runs.csv already pairs
           each failed run with the first successful run on the same repo, workflow and branch).
CULPRIT  = author of the failing commit (runs.csv head_sha -> commits.csv)
FIXER    = author of the fixing commit  (runs.csv fix_sha  -> commits.csv)
KEPT     = episodes fixed by a NEW commit (not a rerun of the same commit), where both authors
           are known human accounts (bots such as Renovate/Dependabot are left out).
Same person = same GitHub account id (or, if missing, same hashed email).

Run:  python3 rq1_prof.py <folder with sample_k50/ and commits/>
"""
import csv
import os
import statistics
import sys
from datetime import datetime

DATA = sys.argv[1] if len(sys.argv) > 1 else "."
csv.field_size_limit(10**8)


def read(path):
    with open(os.path.join(DATA, path), encoding="utf-8", errors="replace", newline="") as f:
        return list(csv.DictReader(f))


runs = read("sample_k50/runs.csv")
authors = {}
for c in read("commits/commits.csv"):
    authors[(c["repository"], c["sha"])] = c


def person(c):
    if not c:
        return None
    if c.get("author_type") == "Bot" or c.get("author_login", "").endswith("[bot]"):
        return "BOT"
    return c.get("author_id") or c.get("author_email_hash") or None


def t(s):
    return datetime.fromisoformat(s.replace("Z", "").replace("T", " "))


# one episode per fixing run: keep the earliest failed run of the streak
first = {}
for r in runs:
    key = (r["repository"], r["fix_run_id"])
    if key not in first or r["started_at"] < first[key]["started_at"]:
        first[key] = r
episodes = list(first.values())

count = {"total": len(episodes), "same_commit_rerun": 0, "unknown_author": 0, "bot": 0}
kept = []
for e in episodes:
    if e["fix_same_commit"].lower() == "true" or e["fix_sha"] == e["head_sha"]:
        count["same_commit_rerun"] += 1
        continue
    a = person(authors.get((e["repository"], e["head_sha"])))
    b = person(authors.get((e["repository"], e["fix_sha"])))
    if a is None or b is None:
        count["unknown_author"] += 1
        continue
    if "BOT" in (a, b):
        count["bot"] += 1
        continue
    hours = (t(e["fix_started_at"]) - t(e["started_at"])).total_seconds() / 3600
    kept.append((e["event"], a == b, hours, e["repository"]))

print(f"Failed runs: {len(runs)} | episodes (failing streaks): {count['total']} "
      f"| repositories: {len({r['repository'] for r in runs})}")
print(f"Left out: fixed by rerunning the same commit {count['same_commit_rerun']}, "
      f"author unknown {count['unknown_author']}, bot culprit or fixer {count['bot']}")
print(f"Kept (human fixed with a new commit): {len(kept)} episodes in {len({k[3] for k in kept})} repositories\n")
print(f"{'event':14s}{'episodes':>9s}{'fixed by someone else':>24s}{'median hours to fix':>22s}")
for ev in ("push", "pull_request", "all"):
    g = [k for k in kept if ev == "all" or k[0] == ev]
    if not g:
        continue
    other = sum(1 for k in g if not k[1])
    print(f"{ev:14s}{len(g):9d}{other:12d} ({other / len(g):5.1%}){statistics.median(k[2] for k in g):18.1f}")
