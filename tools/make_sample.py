"""
make_sample.py - copy our sample run's data into this repository, with every
                 developer email replaced by an anonymous id (dev_001, dev_002, ...).

Why: episodes.csv and candidates.csv name real developers by email. The repository
is public, so we never upload those emails. The same person always gets the same id,
so the scripts still work on the masked files.

Run (from the repository folder):
  python3 tools/make_sample.py ~/ci-data
where ~/ci-data is the folder in which we ran the pipeline.

Copies into data/sample/:
  study_repos.csv, failed_jobs.jsonl, logs/   (collect_logs.py)
  failure_labels.csv, manual_check_sample.csv (label_failures.py, check_labels.py)
  episodes.csv, candidates.csv                (build_episodes.py, rank_fixers.py)
Not copied (too large, or re-creatable): runs.parquet (download from Zenodo), clones/.
The email -> id mapping is NOT saved anywhere.
"""
import gzip
import os
import re
import shutil
import sys

import pandas as pd

SRC = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/ci-data")
DST = os.path.join("data", "sample")
os.makedirs(DST, exist_ok=True)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")

# 1. one anonymous id per developer, in order of first appearance
ids = {}


def anon(x):
    if pd.isna(x) or "@" not in str(x):
        return x
    return ids.setdefault(x, f"dev_{len(ids) + 1:03d}")


people_cols = {"episodes.csv": ["culprit", "fixer"], "candidates.csv": ["candidate"]}
for name, cols in people_cols.items():
    path = os.path.join(SRC, name)
    if not os.path.exists(path):
        print("missing (skipped):", name)
        continue
    df = pd.read_csv(path)
    for c in cols:
        if c in df.columns:
            df[c] = df[c].map(anon)
    df.to_csv(os.path.join(DST, name), index=False)
    print(f"masked {name}: {len(df)} rows")

# 2. files without developer columns: copy, removing any email that appears in text
for name in ("study_repos.csv", "failed_jobs.jsonl", "failure_labels.csv", "manual_check_sample.csv"):
    path = os.path.join(SRC, name)
    if os.path.exists(path):
        text = open(path, encoding="utf-8", errors="replace").read()
        open(os.path.join(DST, name), "w", encoding="utf-8").write(EMAIL.sub("[email]", text))
        print("copied", name)
    else:
        print("missing (skipped):", name)

# 3. logs: same email removal inside each compressed log
src_logs, dst_logs = os.path.join(SRC, "logs"), os.path.join(DST, "logs")
if os.path.isdir(src_logs):
    os.makedirs(dst_logs, exist_ok=True)
    n = 0
    for f in os.listdir(src_logs):
        if f.endswith(".gz"):
            text = gzip.open(os.path.join(src_logs, f), "rt", encoding="utf-8", errors="replace").read()
            with gzip.open(os.path.join(dst_logs, f), "wt", encoding="utf-8") as out:
                out.write(EMAIL.sub("[email]", text))
            n += 1
    print(f"copied {n} logs")

# 4. final check: no email left anywhere in data/sample
left = 0
for root, _, files in os.walk(DST):
    for f in files:
        p = os.path.join(root, f)
        t = (gzip.open(p, "rt", errors="replace") if f.endswith(".gz") else open(p, errors="replace")).read()
        left += len(EMAIL.findall(t))
print(f"{len(ids)} developers masked; emails left in data/sample: {left}")
