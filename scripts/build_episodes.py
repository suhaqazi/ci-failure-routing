"""
build_episodes.py - build failure episodes for the study repositories and find
                    who broke the build (culprit) and who fixed it (fixer).

EPISODE = first failed run of a workflow on a branch -> next successful run.
  culprit = author of the commit the failed run tested
  fixer   = author of the commit the next green run tested
  If the green run tested the SAME commit, nobody fixed anything (likely flaky).

Steps
  1. Read runs.parquet for the study repositories (study_repos.csv, decision 'kept'),
     all of Feb-Sep 2026, push and pull_request runs only.
  2. Build episodes with DuckDB.
  3. Clone each repository (blobless: commits only, small) into clones/ and look up
     commit authors with git. Pull-request commits are fetched too.
  4. Attach the failure type from failure_labels.csv where we have it.
  5. Save episodes.csv and print the first RQ1 numbers.

Needs git installed. No GitHub token needed (public clones).
Run:  python3 build_episodes.py runs.parquet
"""
import csv
import json
import os
import subprocess
import sys
from collections import Counter

import duckdb

RUNS = sys.argv[1] if len(sys.argv) > 1 else "runs.parquet"
BOT_WORDS = ("[bot]", "dependabot", "renovate", "github-actions", "noreply@github.com")

repos = {r["repository"] for r in csv.DictReader(open("study_repos.csv")) if r["decision"].startswith("kept")}
if os.path.exists("failed_jobs.jsonl"):      # repos from earlier collection runs count too
    repos |= {json.loads(l)["repository"] for l in open("failed_jobs.jsonl")}
repos = sorted(repos)
print(f"{len(repos)} study repositories")

con = duckdb.connect()
con.execute("CREATE TABLE study(repository VARCHAR)")
con.executemany("INSERT INTO study VALUES (?)", [(r,) for r in repos])
con.execute(f"""
  CREATE TABLE r AS
  SELECT x.id AS run_id, x.repository, x.path, x.head_branch, x.event, x.head_sha,
         x.conclusion, x.run_attempt, CAST(x.run_started_at AS TIMESTAMP) AS t
  FROM '{RUNS}' x JOIN study USING (repository)
  WHERE x.event IN ('push','pull_request') AND x.conclusion IN ('success','failure')
""")
con.execute("""
  CREATE TABLE e AS
  SELECT *,
    lag(conclusion) OVER w AS prev_conclusion,
    last_value(CASE WHEN conclusion='success' THEN head_sha END IGNORE NULLS)
        OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS last_green_sha,
    first_value(CASE WHEN conclusion='success' THEN run_id END IGNORE NULLS)
        OVER (w ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING) AS fix_run_id
  FROM r
  WINDOW w AS (PARTITION BY repository, path, head_branch ORDER BY t, run_id)
""")
eps = con.execute("""
  SELECT e.repository, e.path, e.head_branch, e.event, e.run_id AS fail_run_id, e.head_sha AS bad_sha,
         e.t AS fail_time, e.last_green_sha, e.fix_run_id, f.head_sha AS fix_sha, f.t AS fix_time
  FROM e LEFT JOIN r f ON f.run_id = e.fix_run_id
  WHERE e.conclusion='failure' AND coalesce(e.prev_conclusion,'success') <> 'failure'
  ORDER BY e.repository, e.t
""").fetchall()
cols = ["repository", "workflow", "branch", "event", "fail_run_id", "bad_sha", "fail_time",
        "last_green_sha", "fix_run_id", "fix_sha", "fix_time"]
eps = [dict(zip(cols, e)) for e in eps]
print(f"{len(eps)} episodes built\n")

# ---------------- git: commit authors ----------------
os.makedirs("clones", exist_ok=True)


def git(repo_dir, *args):
    return subprocess.run(["git", "-C", repo_dir, *args], capture_output=True, text=True).stdout


def ensure_clone(repo):
    d = os.path.join("clones", repo.replace("/", "__"))
    if not os.path.isdir(d):
        print(f"  cloning {repo} ...", flush=True)
        subprocess.run(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout",
                        f"https://github.com/{repo}.git", d], check=False)
        # pull-request commits live under refs/pull/*; fetch them too
        subprocess.run(["git", "-C", d, "fetch", "--quiet", "--filter=blob:none", "origin",
                        "+refs/pull/*/head:refs/remotes/pr/*"], check=False)
    return d


def authors(repo_dir, shas):
    """sha -> author email (lowercase) for the given commits."""
    out, shas = {}, [s for s in set(shas) if s]
    for i in range(0, len(shas), 200):
        txt = git(repo_dir, "log", "--no-walk", "--format=%H|%ae|%an", *shas[i:i + 200])
        if not txt and len(shas[i:i + 200]) > 1:   # one unknown sha makes git fail: retry one by one
            txt = "".join(git(repo_dir, "log", "--no-walk", "--format=%H|%ae|%an", s) for s in shas[i:i + 200])
        for line in txt.splitlines():
            h, email, name = line.split("|", 2)
            out[h] = email.lower()
    return out


def range_authors(repo_dir, good, bad):
    if not good or good == bad:
        return set()
    txt = git(repo_dir, "log", "--format=%ae", f"{good}..{bad}")
    return {l.lower() for l in txt.splitlines() if l}


def is_bot(email):
    return email is None or any(w in email for w in BOT_WORDS)


by_repo = {}
for e in eps:
    by_repo.setdefault(e["repository"], []).append(e)
for repo, lst in by_repo.items():
    d = ensure_clone(repo)
    who = authors(d, [x["bad_sha"] for x in lst] + [x["fix_sha"] for x in lst])
    for x in lst:
        x["culprit"] = who.get(x["bad_sha"])
        x["fixer"] = who.get(x["fix_sha"]) if x["fix_sha"] and x["fix_sha"] != x["bad_sha"] else None
        x["n_commit_authors"] = len({a for a in range_authors(d, x["last_green_sha"], x["bad_sha"]) if not is_bot(a)})
    print(f"  {repo}: {len(lst)} episodes, culprit found for {sum(1 for x in lst if x['culprit'])}", flush=True)

# ---------------- failure type from label_failures.py ----------------
label_of = {}
if os.path.exists("failure_labels.csv"):
    order = ["code:test", "code:build", "code:lint", "dependency", "infrastructure", "unknown"]
    for r in csv.DictReader(open("failure_labels.csv")):
        rid, lab = int(r["run_id"]), r["final_label"]
        if rid not in label_of or order.index(lab) < order.index(label_of[rid]):
            label_of[rid] = lab          # a run with a code failure counts as code

for x in eps:
    x["fixed"] = x["fix_sha"] is not None
    x["same_commit_passed"] = x["fixed"] and x["fix_sha"] == x["bad_sha"]
    x["hours_to_fix"] = round((x["fix_time"] - x["fail_time"]).total_seconds() / 3600, 2) if x["fixed"] else None
    x["failure_type"] = "flaky" if x["same_commit_passed"] else label_of.get(x["fail_run_id"], "not labelled")
    if x["fixer"] and x["culprit"]:
        x["fixer_relation"] = "bot" if is_bot(x["fixer"]) else ("culprit" if x["fixer"] == x["culprit"] else "someone else")
    else:
        x["fixer_relation"] = ""

out_cols = cols + ["culprit", "fixer", "n_commit_authors", "fixed", "same_commit_passed", "hours_to_fix",
                   "failure_type", "fixer_relation"]
with open("episodes.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=out_cols)
    w.writeheader()
    for x in eps:
        w.writerow({k: x.get(k) for k in out_cols})

# ---------------- first RQ1 numbers ----------------
print(f"\nEpisodes: {len(eps)}")
print(f"  fixed later in the data:  {sum(x['fixed'] for x in eps)}")
print(f"  same commit passed (flaky hint): {sum(x['same_commit_passed'] for x in eps)}")
print("  failure types:", dict(Counter(x["failure_type"] for x in eps).most_common()))
for ev in ("push", "pull_request"):
    sub = [x for x in eps if x["event"] == ev and x["fixer_relation"] in ("culprit", "someone else")]
    if sub:
        self_fix = sum(x["fixer_relation"] == "culprit" for x in sub) / len(sub)
        times = sorted(x["hours_to_fix"] for x in sub)
        print(f"\n  {ev}: {len(sub)} episodes fixed by a human with a new commit")
        print(f"    fixed by the person who broke it: {self_fix:.0%}   by someone else: {1 - self_fix:.0%}")
        print(f"    median hours to fix: {times[len(times) // 2]}")
amb = [x for x in eps if x["fixer_relation"] in ("culprit", "someone else")]
if amb:
    multi = [x for x in amb if x["n_commit_authors"] > 1]
    print(f"\n  episodes whose breaking commits have >1 author (ambiguity check a): {len(multi)} of {len(amb)}")
print("\nSaved episodes.csv")
