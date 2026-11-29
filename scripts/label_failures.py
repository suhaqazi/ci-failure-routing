"""
label_failures.py - Stage 1 of the tool: label each failed job's failure type,
                    once from the failed STEP NAME and once from the LOG, then compare.

Labels
  infrastructure  setup steps (Set up job, checkout, cache, artifacts), runner/network/disk problems
  dependency      installing packages failed (npm ci, pip install, resolution/download errors)
  code:lint       linters / formatters / type checkers
  code:build      compilation / build errors
  code:test       failing tests
  unknown         no rule matched

Why two labels: logs exist only for the last weeks of GHARuns. If step names agree
with logs often enough, we can trust step names for the months without logs.

Input  (same folder): failed_jobs.jsonl, logs/
Output:
  failure_labels.csv        one row per failed job, both labels and the final label
  manual_check_sample.csv   196 jobs (stratified by label, max 10% per repo) for the
                            one manual check in our design; two empty columns to fill
Prints: label counts, step-vs-log agreement, Cohen's kappa, and a confusion table.

Run:  python3 label_failures.py
"""
import collections
import csv
import gzip
import json
import random
import re

SEED, MANUAL_N, CAP_SHARE = 42, 196, 0.10

STEP_RULES = [  # checked in this order; first match wins
    ("infrastructure", r"^(set up job|complete job)$|checkout|cache|artifact|^post |login|docker/setup|set up docker|set up qemu"),
    ("code:lint", r"lint|format|eslint|prettier|flake8|ruff|clippy|rubocop|golangci|style|mypy|typecheck|type check|pre-commit|spell"),
    ("code:test", r"test|spec|pytest|jest|junit|e2e|coverage|check"),
    ("code:build", r"build|compile|make|gradle|maven|mvn|cargo|tsc|bundle exec rake|cmake|bazel|xcodebuild|package"),
    ("dependency", r"install|npm ci|yarn|pnpm|pip|poetry|composer|dependencies|deps|restore|bundler|go mod|setup-(node|python|java|go|ruby)|set up (node|python|java|jdk|go|ruby)"),
]
LOG_RULES = [
    ("infrastructure", r"runner has received a shutdown signal|lost communication with the server|no space left on device"
                       r"|etimedout|econnreset|econnrefused|rate limit|503 service unavailable|502 bad gateway"
                       r"|operation was canceled|exceeded the maximum execution time|timed out after|exit code 143"),
    ("dependency", r"npm err! code (e404|eresolve|etarget)|could not resolve dependencies|no matching distribution found"
                   r"|resolutionimpossible|could not find a version that satisfies|unable to resolve dependency"
                   r"|failed to download|package .* not found|could not resolve host"),
    ("code:lint", r"eslint|prettier|flake8|ruff |clippy|rubocop|golangci|would reformat|code style issues|lint(ing)? (error|failed)"
                  r"|mypy|found \d+ errors? in \d+ files?"),
    ("code:build", r"error ts\d+|error\[e\d+\]|cannot find symbol|compilation failed|build failed|undefined reference"
                   r"|syntaxerror|modulenotfounderror|importerror|could not compile|error: expected|fatal error:"),
    ("code:test", r"assertionerror|\bassert|tests? failed|\d+ failed|failures:|--- fail|test result: failed|failing tests?"
                  r"|\bfail\b|expected .* (to|but)|✕|✗"),
]


def label(text, rules):
    t = (text or "").lower()
    for name, pattern in rules:
        if re.search(pattern, t):
            return name
    return "unknown"


def coarse(lbl):
    return "code" if lbl.startswith("code") else lbl


rows = []
for line in open("failed_jobs.jsonl"):
    d = json.loads(line)
    for j in d["jobs"]:
        steps = " | ".join(j["failed_steps"])
        step_lbl = label(steps or j["job_name"], STEP_RULES) if steps else "infrastructure"
        # a job that failed without any failed step usually timed out or was cancelled
        log_lbl = None
        if j["log"]:
            with gzip.open(j["log"], "rt", encoding="utf-8", errors="replace") as f:
                log_lbl = label(f.read(), LOG_RULES)
        final = log_lbl if log_lbl not in (None, "unknown") else step_lbl
        rows.append({"repository": d["repository"], "run_id": d["run_id"], "job_id": j["job_id"],
                     "job_name": j["job_name"], "failed_steps": steps, "has_log": bool(j["log"]),
                     "step_label": step_lbl, "log_label": log_lbl or "", "final_label": final})

with open("failure_labels.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print(f"Failed jobs: {len(rows)} in {len({r['repository'] for r in rows})} repositories "
      f"({sum(r['has_log'] for r in rows)} with a log)\n")
print("Final labels:")
for k, v in collections.Counter(r["final_label"] for r in rows).most_common():
    print(f"  {k:15s} {v:6d}  ({v / len(rows):.0%})")

# ---- step name vs log: on jobs that have a log, at most 39 per repository ----
rng = random.Random(SEED)
with_log = [r for r in rows if r["has_log"]]
per_repo = collections.defaultdict(list)
for r in with_log:
    per_repo[r["repository"]].append(r)
cap = 39  # 10% of the 385 logs our design needs (Cochran, 95%, +/-5%)
cmp_rows = []
for repo, lst in per_repo.items():
    rng.shuffle(lst)
    cmp_rows += lst[:cap]

pairs = [(coarse(r["step_label"]), coarse(r["log_label"])) for r in cmp_rows]
cats = sorted({c for p in pairs for c in p})
n = len(pairs)
agree = sum(a == b for a, b in pairs) / n
pa = collections.Counter(a for a, _ in pairs)
pb = collections.Counter(b for _, b in pairs)
pe = sum(pa[c] * pb[c] for c in cats) / (n * n)
kappa = (agree - pe) / (1 - pe) if pe < 1 else 1.0
print(f"\nStep name vs log (coarse labels), {n} jobs, max {cap} per repository:")
print(f"  agreement {agree:.1%}   Cohen's kappa {kappa:.2f}")
print("  rows = step label, columns = log label")
print("  " + " " * 15 + "".join(f"{c[:12]:>13s}" for c in cats))
conf = collections.Counter(pairs)
for a in cats:
    print(f"  {a[:15]:15s}" + "".join(f"{conf[(a, b)]:13d}" for b in cats))

# ---- the one manual check: 196 jobs, stratified by final label, max 10% per repository ----
by_label = collections.defaultdict(list)
for r in with_log:
    by_label[coarse(r["final_label"])].append(r)
sample, per_repo_count = [], collections.Counter()
repo_cap = max(1, int(MANUAL_N * CAP_SHARE))
labels = sorted(by_label)
for lst in by_label.values():
    rng.shuffle(lst)
while len(sample) < MANUAL_N and any(by_label.values()):
    for lab in labels:
        while by_label[lab]:
            r = by_label[lab].pop()
            if per_repo_count[r["repository"]] < repo_cap:
                sample.append(r)
                per_repo_count[r["repository"]] += 1
                break
        if len(sample) >= MANUAL_N:
            break
with open("manual_check_sample.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["repository", "job_id", "job_name", "failed_steps", "log_file", "tool_label",
                "label_suha", "label_ekemini"])
    for r in sample:
        w.writerow([r["repository"], r["job_id"], r["job_name"], r["failed_steps"],
                    f"logs/{r['job_id']}.txt.gz", coarse(r["final_label"]), "", ""])
print(f"\nmanual_check_sample.csv: {len(sample)} jobs for the manual check "
      f"(target {MANUAL_N}; fewer if the 10%-per-repository cap runs out)")
print("Saved failure_labels.csv")
