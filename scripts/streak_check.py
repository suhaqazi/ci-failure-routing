"""
streak_check.py - hand-check who really broke and who really fixed a CI failure (Post-D3).

Why: our old method said culprit = author of the first red commit, fixer = author of the
commit whose run turned green. Dr. Ghaleb's paper (Ghaleb et al., TSE 2021) shows this can
name the wrong person. Here each of us reads 20 real streaks and decides by hand.

A streak = all failed runs on Dr. Ghaleb's data that end at the same green run (fix_run_id).
Sample: 10 push + 10 pull_request streaks, picked at random (seed 7), the same for both of us.

For each streak the script shows:
  - every red run in order: when, which commit, who pushed it, which job/step failed
  - every commit between the first red commit and the green commit (who, message, files)
  - what the OLD method says
Then you type who broke it and who fixed it. People are shown as letters (A, B, C...);
the answers file stores only letters, never names.

Run (from the repository folder):
  python3 scripts/streak_check.py ~/Downloads/ci-data/prof --who suha
  python3 scripts/streak_check.py ~/Downloads/ci-data/prof --who ekemini
  python3 scripts/streak_check.py ~/Downloads/ci-data/prof --compare
Answers are saved after every streak in data/streak_check/answers_<who>.csv.
You can quit with q and continue later.
"""
import argparse
import csv
import gzip
import os
import random
import sys

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("data", help="folder with sample_k50/ and commits/")
ap.add_argument("--who", choices=["suha", "ekemini"])
ap.add_argument("--compare", action="store_true")
ap.add_argument("--n", type=int, default=10, help="streaks per event type (default 10)")
ap.add_argument("--export", action="store_true", help="save a small copy of the data for just these streaks (to send to a teammate)")
A = ap.parse_args()

OUT = os.path.join("data", "streak_check")
os.makedirs(OUT, exist_ok=True)
FIELDS = ["streak", "event", "old_culprit", "old_fixer", "culprit", "fixer", "confidence", "note"]


def read(*p):
    return pd.read_csv(os.path.join(A.data, *p), dtype=str, keep_default_na=False)


def load_answers(who):
    f = os.path.join(OUT, f"answers_{who}.csv")
    return {r["streak"]: r for r in csv.DictReader(open(f))} if os.path.exists(f) else {}


# ---------------- compare mode ----------------
if A.compare:
    s, e = load_answers("suha"), load_answers("ekemini")
    both = sorted(set(s) & set(e))
    if not both:
        sys.exit("No streak answered by both of you yet.")
    # a blank answer means the rater could not decide, so it counts the same as "?"
    norm = lambda x: ",".join(sorted(t.strip().upper() for t in x.split(",") if t.strip())) or "?"
    agree_fix = [k for k in both if norm(s[k]["fixer"]) == norm(e[k]["fixer"])]
    agree_cul = [k for k in both if norm(s[k]["culprit"]) == norm(e[k]["culprit"])]
    print(f"Streaks answered by both: {len(both)}")
    print(f"  You agree on the fixer:  {len(agree_fix)} of {len(both)} ({len(agree_fix)/len(both):.0%})")
    print(f"  You agree on the culprit: {len(agree_cul)} of {len(both)} ({len(agree_cul)/len(both):.0%})")

    # kappa on a yes/no question both answered: "was the old method's fixer right?"
    ys = [norm(s[k]["fixer"]) == norm(s[k]["old_fixer"]) for k in both]
    ye = [norm(e[k]["fixer"]) == norm(e[k]["old_fixer"]) for k in both]
    po = sum(a == b for a, b in zip(ys, ye)) / len(both)
    p1, p2 = sum(ys) / len(both), sum(ye) / len(both)
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    print(f"  Cohen's kappa on 'old method named the right fixer? (yes/no)': {kappa:.2f}")

    print("\nOn the streaks where you agree:")
    for what, agreed, old in (("fixer", agree_fix, "old_fixer"), ("culprit", agree_cul, "old_culprit")):
        known = [k for k in agreed if norm(s[k][what]) not in ("", "?")]
        right = [k for k in known if norm(s[k][what]) == norm(s[k][old])]
        if known:
            print(f"  old method named the right {what}: {len(right)} of {len(known)} ({len(right)/len(known):.0%})")
    print("\nSplit by push and PR (streaks where you agree):")
    for what, agreed, old in (("fixer", agree_fix, "old_fixer"), ("culprit", agree_cul, "old_culprit")):
        for ev in ("push", "pull_request"):
            ks = [k for k in agreed if s[k]["event"] == ev]
            right = sum(norm(s[k][what]) == norm(s[k][old]) for k in ks)
            unsure = sum(norm(s[k][what]) == "?" for k in ks)
            print(f"  {what:<8}{ev:<13}: {len(ks)} agreed -> old method right {right}, "
                  f"named a different person {len(ks) - right - unsure}, we could not tell {unsure}")
    print("\nStreaks to discuss (you disagree on the fixer or culprit):")
    for k in both:
        if k not in agree_fix or k not in agree_cul:
            print(f"  {k}: Suha culprit={s[k]['culprit']} fixer={s[k]['fixer']} | "
                  f"Ekemini culprit={e[k]['culprit']} fixer={e[k]['fixer']}")
    sys.exit()

if not A.who and not A.export:
    sys.exit("Say who you are: --who suha  or  --who ekemini  (or use --compare)")

# ---------------- load data ----------------
print("Loading Dr. Ghaleb's data (takes a moment)...", flush=True)
runs = read("sample_k50", "runs.csv")
jobs = read("sample_k50", "jobs.csv")
commits = read("commits", "commits.csv")[["repository", "sha", "author_login", "author_type"]]
frc = read("commits", "fix_range_commits.csv")
frf = read("commits", "fix_range_files.csv")

runs = runs[runs["fix_same_commit"].str.lower() != "true"]
runs = runs[runs["fix_run_id"] != ""]
author = {(r.repository, r.sha): (r.author_login or "?") for r in commits.itertuples()}

# ---------------- the same random sample for both of us ----------------
streaks = runs.groupby(["repository", "fix_run_id"])
keys = {"push": [], "pull_request": []}
for (repo, fix), g in streaks:
    ev = g["event"].iloc[0]
    if ev in keys:
        keys[ev].append((repo, fix))
fixed_list = os.path.join(A.data, "streaks.csv")
if os.path.exists(fixed_list):          # a small exported copy: use its exact list
    lst = pd.read_csv(fixed_list, dtype=str)
    sample = [(r.event, tuple(r.streak.rsplit("#", 1))) for r in lst.itertuples()]
else:
    rng = random.Random(7)
    sample = []
    for ev in ("push", "pull_request"):
        ks = sorted(keys[ev])
        sample += [(ev, k) for k in rng.sample(ks, min(A.n, len(ks)))]
pd.DataFrame([{"streak": f"{r}#{f}", "event": ev} for ev, (r, f) in sample]).to_csv(
    os.path.join(OUT, "streaks.csv"), index=False)

if A.export:
    import shutil
    ex = os.path.join(OUT, "export")
    os.makedirs(os.path.join(ex, "sample_k50", "logs"), exist_ok=True)
    os.makedirs(os.path.join(ex, "commits"), exist_ok=True)
    pairs = {(r, f) for _, (r, f) in sample}
    sr = runs[[(a, b) in pairs for a, b in zip(runs.repository, runs.fix_run_id)]]
    sr.to_csv(os.path.join(ex, "sample_k50", "runs.csv"), index=False)
    sj = jobs[jobs.run_id.isin(sr.run_id)]
    sj.to_csv(os.path.join(ex, "sample_k50", "jobs.csv"), index=False)
    shas = set(sr.head_sha) | set(sr.fix_sha)
    c_all = read("commits", "commits.csv")
    c_all[c_all.sha.isin(shas)].to_csv(os.path.join(ex, "commits", "commits.csv"), index=False)
    fixes = set(zip(sr.repository, sr.fix_sha))
    keep = lambda d: d[[(a, b) in fixes for a, b in zip(d.repository, d.fixing_sha)]]
    keep(frc).to_csv(os.path.join(ex, "commits", "fix_range_commits.csv"), index=False)
    keep(frf).to_csv(os.path.join(ex, "commits", "fix_range_files.csv"), index=False)
    for path in sj.log:
        for base in (os.path.join(A.data, "sample_k50"), A.data):
            src = os.path.join(base, path)
            if path and os.path.exists(src):
                shutil.copy(src, os.path.join(ex, "sample_k50", path))
                break
    pd.DataFrame([{"streak": f"{r}#{f}", "event": ev} for ev, (r, f) in sample]).to_csv(
        os.path.join(ex, "streaks.csv"), index=False)
    z = shutil.make_archive(os.path.join(OUT, "streak_data"), "zip", ex)
    print(f"Saved {z} ({os.path.getsize(z)//1024} KB). Send this zip to your teammate.")
    sys.exit()

done = load_answers(A.who)
outfile = os.path.join(OUT, f"answers_{A.who}.csv")
print(f"{len(done)} of {len(sample)} streaks already answered by {A.who}.\n")


def log_lines(path):
    for base in (os.path.join(A.data, "sample_k50"), A.data):
        f = os.path.join(base, path)
        if path and os.path.exists(f):
            try:
                lines = gzip.open(f, "rt", errors="replace").read().splitlines()
            except OSError:
                return []
            idx = [i for i, l in enumerate(lines) if "##[error]" in l]
            if not idx:
                return lines[-4:]
            i = idx[0]
            return [l[29:] if len(l) > 29 and l[4] == "-" else l for l in lines[max(0, i - 4): i + 1]]
    return []


for n, (ev, (repo, fix)) in enumerate(sample, 1):
    sid = f"{repo}#{fix}"
    if sid in done:
        continue
    g = streaks.get_group((repo, fix)).sort_values("started_at")
    first_sha, fix_sha = g["head_sha"].iloc[0], g["fix_sha"].iloc[0]

    rng_commits = frc[(frc.repository == repo) & (frc.fixing_sha == fix_sha) & (frc.failing_sha == first_sha)]
    if rng_commits.empty:
        rng_commits = frc[(frc.repository == repo) & (frc.fixing_sha == fix_sha) &
                          (frc.failing_sha.isin(g["head_sha"]))]
    rng_commits = rng_commits.copy()
    rng_commits["pos"] = pd.to_numeric(rng_commits["position"], errors="coerce")
    rng_commits = rng_commits.sort_values("pos").drop_duplicates("sha")

    # letters for every person in this streak
    people = []
    def letter(login):
        login = login or "?"
        if login not in people:
            people.append(login)
        return chr(ord("A") + people.index(login))

    print("=" * 90)
    print(f"[{n}/{len(sample)}]  {repo}   {ev}   branch: {g['branch'].iloc[0]}")
    print(f"workflow: {g['workflow_path'].iloc[0]}")
    print("-" * 90)
    print("RED RUNS, in order:")
    for r in g.itertuples():
        who = author.get((repo, r.head_sha), "?")
        print(f"  {r.started_at}  commit {r.head_sha[:7]}  pushed by {letter(who)}"
              f"{'  (bot)' if who.endswith('[bot]') else ''}   run {r.run_id}")
        for j in jobs[(jobs.run_id == r.run_id) & (jobs.role == "failed")].itertuples():
            print(f"      failed: {j.job_name[:45]}  /  step: {j.failed_steps[:40]}")
            for l in log_lines(j.log):
                print(f"         | {l[:110]}")
    fixer_login = author.get((repo, fix_sha), "?")
    print(f"GREEN RUN:  {g['fix_started_at'].iloc[0]}  commit {fix_sha[:7]}  pushed by {letter(fixer_login)}   run {fix}")
    print("-" * 90)
    print(f"COMMITS BETWEEN the first red commit and the green commit ({len(rng_commits)}):")
    if rng_commits.empty:
        print("  (none listed in the data)")
    for c in rng_commits.itertuples():
        msg = (c.message or "").splitlines()[0][:60] if c.message else ""
        print(f"  {int(c.pos) if c.pos == c.pos else '?':>3}. {c.sha[:7]}  by {letter(c.author_login)}"
              f"{'  (bot)' if (c.author_type == 'Bot' or c.author_login.endswith('[bot]')) else ''}  \"{msg}\"")
    if not rng_commits.empty:
        fl = frf[(frf.repository == repo) & (frf.fixing_sha == fix_sha)]["filename"].drop_duplicates().tolist()
        print(f"  files changed in between ({len(fl)}): {', '.join(fl[:6])}{' ...' if len(fl) > 6 else ''}")
    print("-" * 90)
    old_c, old_f = letter(author.get((repo, first_sha), "?")), letter(fixer_login)
    print(f"OLD METHOD says:  broke it = {old_c}   fixed it = {old_f}")
    print("People:  " + "   ".join(f"{chr(65+i)} = {p}" for i, p in enumerate(people)))
    print("-" * 90)
    print("Your answer. Use letters; several people: A,B   can't tell: ?   quit: q")
    cul = input("  Who really BROKE it?  > ").strip()
    if cul.lower() == "q":
        break
    fx = input("  Who really FIXED it?  > ").strip()
    if fx.lower() == "q":
        break
    conf = ""
    while conf not in ("c", "a", "u"):
        conf = input("  How sure?  c = clear   a = ambiguous   u = can't tell  > ").strip().lower()
    note = input("  Short reason (optional)  > ").strip()
    new = not os.path.exists(outfile)
    with open(outfile, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({"streak": sid, "event": ev, "old_culprit": old_c, "old_fixer": old_f,
                    "culprit": cul.upper(), "fixer": fx.upper(),
                    "confidence": {"c": "clear", "a": "ambiguous", "u": "cant_tell"}[conf], "note": note})
    print("Saved.\n")

print(f"\nAnswers so far are in {outfile}. When both of you are done: --compare")