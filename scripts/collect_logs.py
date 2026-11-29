"""
collect_logs.py - download GitHub Actions failure logs for GHARuns runs
                  before GitHub deletes them (public repos: at most 90 days).

Two modes
---------
sample : our study sample. Picks random eligible repositories (not a fork, not
         archived, >= 3 human commit authors Feb-Sep 2026) and stops once it has
         385 logs (Cochran, 95% confidence, +/-5%) with at most 10% (39) counted
         per repository, i.e. logs from >= 10 projects.
full   : every failed push / pull_request run in the log window, OLDEST FIRST
         (oldest logs are deleted first). No eligibility checks here; filtering
         is done offline afterwards. Use --repo-fraction / --max-runs to limit.

Output (in --out, default: current folder)
------------------------------------------
failed_jobs.jsonl   one line per run: failed jobs, failed step names, log file
logs/<job_id>.txt.gz  error lines + last 150 lines of each failed job's log
study_repos.csv     (sample mode) every repository considered and why kept/skipped

The script is resumable: runs already in failed_jobs.jsonl are skipped.

Usage
-----
  pip install duckdb requests
  export GITHUB_TOKENS=token1,token2      # one or more tokens (public read-only is enough)
  python3 collect_logs.py --runs runs.parquet --mode sample
  python3 collect_logs.py --runs runs.parquet --mode full --workers 8
  python3 collect_logs.py --runs runs.parquet --mode full --estimate-only
"""
import argparse
import csv
import datetime as dt
import gzip
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import duckdb
import requests

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs.parquet", help="GHARuns runs.parquet")
ap.add_argument("--mode", choices=["sample", "full"], default="sample")
ap.add_argument("--out", default=".", help="output folder")
ap.add_argument("--window-days", type=int, default=85, help="log window (GitHub keeps <= 90 days)")
ap.add_argument("--workers", type=int, default=4, help="parallel requests (full mode)")
ap.add_argument("--repo-fraction", type=float, default=1.0, help="full mode: random share of repositories")
ap.add_argument("--max-runs", type=int, default=0, help="full mode: stop after this many runs (0 = no limit)")
ap.add_argument("--estimate-only", action="store_true", help="print the workload and stop")
ap.add_argument("--seed", type=int, default=42)
A = ap.parse_args()

# sample-mode rule (justified in our Deliverable 2)
NEEDED_LOGS, CAP_PER_REPO, MIN_REPOS = 385, 39, 10
RUNS_PER_REPO, MIN_FAILED_IN_WINDOW, MIN_HUMAN_AUTHORS = 60, 10, 3
STUDY_START, STUDY_END = "2026-02-01T00:00:00Z", "2026-09-26T23:59:59Z"
CALLS_PER_RUN = 2.5  # 1 jobs call + about 1.5 failed-job logs (measured on our sample)

tokens = [t.strip() for t in (os.environ.get("GITHUB_TOKENS") or os.environ.get("GITHUB_TOKEN") or "").split(",") if t.strip()]
if not tokens and not A.estimate_only:
    sys.exit("Set a token first:  export GITHUB_TOKENS=token1[,token2,...]")
ERROR_LINE = re.compile(r"error|fail|exception|traceback|assert|panic|fatal|cannot|not found|exit code", re.I)


class TokenPool:
    """Rotates tokens; when one is exhausted, uses another or waits for the reset."""
    def __init__(self, toks):
        self.toks = {t: 0.0 for t in toks}   # token -> time it becomes usable again
        self.lock, self.i = threading.Lock(), 0

    def get(self):
        while True:
            with self.lock:
                now, order = time.time(), list(self.toks)
                for k in range(len(order)):
                    t = order[(self.i + k) % len(order)]
                    if self.toks[t] <= now:
                        self.i = (self.i + k + 1) % len(order)
                        return t
                wait = min(self.toks.values()) - now + 2
            print(f"   all tokens at their hourly limit, waiting {int(wait)} s ...", flush=True)
            time.sleep(max(wait, 2))

    def exhausted(self, t, reset):
        with self.lock:
            self.toks[t] = reset


POOL = TokenPool(tokens) if tokens else None
LOCAL = threading.local()


def gh(url, **params):
    if not hasattr(LOCAL, "s"):
        LOCAL.s = requests.Session()
    tries = 0
    while True:
        tok = POOL.get()
        try:
            r = LOCAL.s.get(url, params=params, timeout=60, headers={
                "Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28"})
        except requests.exceptions.RequestException as e:
            tries += 1
            if tries > 5:
                raise
            print(f"   network hiccup ({type(e).__name__}), retrying in {10 * tries} s ...", flush=True)
            time.sleep(10 * tries)
            continue
        if r.status_code in (403, 429) and r.headers.get("X-RateLimit-Remaining") == "0":
            POOL.exhausted(tok, float(r.headers.get("X-RateLimit-Reset", time.time() + 60)))
            continue
        if r.status_code in (403, 429) and "secondary rate limit" in r.text.lower():
            time.sleep(60)
            continue
        return r


def keep_useful(text, tail=150):
    lines = text.splitlines()
    errors = [l for l in lines[:-tail] if ERROR_LINE.search(l)][-300:]
    return "\n".join(errors + ["----- last lines -----"] + lines[-tail:])


os.makedirs(os.path.join(A.out, "logs"), exist_ok=True)
JSONL = os.path.join(A.out, "failed_jobs.jsonl")
done_runs, logs_per_repo = set(), {}
if os.path.exists(JSONL):
    for line in open(JSONL):
        d = json.loads(line)
        done_runs.add(d["run_id"])
        logs_per_repo[d["repository"]] = logs_per_repo.get(d["repository"], 0) + sum(1 for j in d["jobs"] if j["log"])
WRITE = threading.Lock()
OUT = open(JSONL, "a")


def fetch_run(repo, run_id):
    """Get the failed jobs of one run and save their logs. Returns number of logs saved."""
    r = gh(f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/jobs", filter="latest", per_page=100)
    rec, saved = {"run_id": run_id, "repository": repo, "status": r.status_code, "jobs": []}, 0
    if r.status_code == 200:
        for job in r.json().get("jobs", []):
            if job.get("conclusion") != "failure":
                continue
            e = {"job_id": job["id"], "job_name": job["name"],
                 "failed_steps": [s["name"] for s in job.get("steps", []) if s.get("conclusion") == "failure"],
                 "started_at": job.get("started_at"), "completed_at": job.get("completed_at"), "log": None}
            lg = gh(f"https://api.github.com/repos/{repo}/actions/jobs/{job['id']}/logs")
            if lg.status_code == 200:
                path = f"logs/{job['id']}.txt.gz"
                with gzip.open(os.path.join(A.out, path), "wt", encoding="utf-8") as f:
                    f.write(keep_useful(lg.text))
                e["log"], saved = path, saved + 1
            rec["jobs"].append(e)
    with WRITE:
        OUT.write(json.dumps(rec) + "\n")
        OUT.flush()
        done_runs.add(run_id)
        logs_per_repo[repo] = logs_per_repo.get(repo, 0) + saved
    return saved


window_start = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=A.window_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
print(f"Log window: runs started after {window_start}. Loading failed runs ...", flush=True)
con = duckdb.connect()
con.execute(f"""CREATE TABLE w AS SELECT id AS run_id, repository, run_started_at FROM '{A.runs}'
               WHERE event IN ('push','pull_request') AND conclusion='failure'
                 AND run_started_at >= '{window_start}'""")

if A.mode == "full":
    repos = [r[0] for r in con.execute("SELECT DISTINCT repository FROM w ORDER BY 1").fetchall()]
    random.Random(A.seed).shuffle(repos)
    repos = set(repos[:max(1, int(len(repos) * A.repo_fraction))])
    con.execute("CREATE TABLE keep(repository VARCHAR)")
    con.executemany("INSERT INTO keep VALUES (?)", [(r,) for r in repos])
    todo = [(r, i) for r, i in con.execute(
        "SELECT w.repository, w.run_id FROM w JOIN keep USING (repository) ORDER BY run_started_at").fetchall()
        if i not in done_runs]
    if A.max_runs:
        todo = todo[:A.max_runs]
    calls = len(todo) * CALLS_PER_RUN
    hours = calls / (5000 * max(1, len(tokens)))
    print(f"{len(repos)} repositories, {len(todo)} failed runs to fetch (oldest first)")
    print(f"About {int(calls):,} API calls = about {hours:,.1f} hours with {max(1, len(tokens))} token(s) "
          f"(5,000 calls per token per hour)")
    if A.estimate_only:
        sys.exit(0)
    total, t0 = 0, time.time()
    with ThreadPoolExecutor(A.workers) as ex:
        for k, n in enumerate(ex.map(lambda x: fetch_run(*x), todo), 1):
            total += n
            if k % 200 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} runs | logs saved {total} | {(time.time() - t0) / 3600:.1f} h", flush=True)
    print(f"\nDone. Runs fetched: {len(todo)} | logs saved: {total}")
    sys.exit(0)

# ---------------- sample mode ----------------
cands = [r[0] for r in con.execute(f"""SELECT repository FROM w GROUP BY repository
          HAVING count(*) >= {MIN_FAILED_IN_WINDOW} ORDER BY repository""").fetchall()]
random.Random(A.seed).shuffle(cands)
print(f"{len(cands)} candidate repositories (>= {MIN_FAILED_IN_WINDOW} failed runs in the window)\n")
if A.estimate_only:
    sys.exit(0)


def eligible(repo):
    r = gh(f"https://api.github.com/repos/{repo}")
    if r.status_code != 200:
        return False, 0, f"skip: repo not available ({r.status_code})"
    info = r.json()
    if info.get("fork") or info.get("archived"):
        return False, 0, "skip: fork or archived"
    humans = set()
    for page in range(1, 6):
        c = gh(f"https://api.github.com/repos/{repo}/commits", since=STUDY_START, until=STUDY_END,
               per_page=100, page=page)
        if c.status_code != 200:
            break
        batch = c.json()
        for cm in batch:
            a = cm.get("author") or {}
            who = a.get("login") or ((cm.get("commit") or {}).get("author") or {}).get("email", "")
            if who and a.get("type") != "Bot" and not who.endswith("[bot]"):
                humans.add(who.lower())
        if len(batch) < 100 or len(humans) >= MIN_HUMAN_AUTHORS + 5:
            break
    if len(humans) < MIN_HUMAN_AUTHORS:
        return False, len(humans), f"skip: only {len(humans)} human authors"
    return True, len(humans), "kept"


def counted():
    return sum(min(n, CAP_PER_REPO) for n in logs_per_repo.values())


decisions = []
for repo in cands:
    if counted() >= NEEDED_LOGS and sum(1 for v in logs_per_repo.values() if v) >= MIN_REPOS:
        break
    ok, n_h, why = eligible(repo)
    if not ok:
        decisions.append((repo, n_h, 0, why))
        continue
    runs = [r[0] for r in con.execute("SELECT run_id FROM w WHERE repository=? ORDER BY run_id", [repo]).fetchall()]
    random.Random(A.seed).shuffle(runs)
    for run_id in runs[:RUNS_PER_REPO]:
        if run_id not in done_runs:
            fetch_run(repo, run_id)
    n = logs_per_repo.get(repo, 0)
    decisions.append((repo, n_h, n, "kept" if n else "kept, but no logs left on GitHub"))
    print(f"  {repo}: {n} logs | progress {min(counted(), NEEDED_LOGS)}/{NEEDED_LOGS} counted, "
          f"{sum(1 for v in logs_per_repo.values() if v)} repos with logs", flush=True)
OUT.close()
with open(os.path.join(A.out, "study_repos.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["repository", "human_authors_found", "logs_saved", "decision"])
    w.writerows(decisions)
print(f"\nDone. Logs counted toward 385: {counted()} | repositories with logs: "
      f"{sum(1 for v in logs_per_repo.values() if v)} | total logs saved: {sum(logs_per_repo.values())}")
