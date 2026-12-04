"""
check_labels.py - the one manual check: label failed jobs by hand, then measure
                  how accurate our automatic failure-type rules are.

LABEL (each person separately; the tool's guess is HIDDEN so it cannot bias you)
  python3 check_labels.py --who ekemini              all 196 jobs
  python3 check_labels.py --who suha --sample 50     a fixed random 50 of them (for agreement)
  For each job it shows the failed step and the error part of the log, then you type:
    1 test   2 build   3 lint   4 dependency   5 infrastructure   0 unclear
    o open the FULL log on GitHub in your browser (when the short log is not enough)
    s skip for now   q quit (progress is saved after every answer; run again to continue)

REPORT (after both have labelled)
  python3 check_labels.py --report
  - Cohen's kappa between the two people, on the jobs both labelled (are the labels objective?)
  - the tool's precision and recall per type, against the human label of every labelled job
    (where both labelled: only jobs you agreed on; where one labelled: that person's label)
  - the jobs you disagreed on, to discuss

Input: manual_check_sample.csv (made by label_failures.py) and the logs/ folder.
"""
import argparse
import collections
import random
import csv
import gzip
import os
import re
import webbrowser

LABELS = {"1": "code:test", "2": "code:build", "3": "code:lint", "4": "dependency",
          "5": "infrastructure", "0": "unclear"}
FILE = "manual_check_sample.csv"
SHOW_LINES = 40

ap = argparse.ArgumentParser()
ap.add_argument("--who", choices=["suha", "ekemini"])
ap.add_argument("--sample", type=int, default=0, help="label only a fixed random N of the jobs")
ap.add_argument("--report", action="store_true")
A = ap.parse_args()

rows = list(csv.DictReader(open(FILE)))
fields = list(rows[0].keys())


def save():
    with open(FILE, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


STAMP = re.compile(r"^\ufeff?\d{4}-\d\d-\d\dT[\d:.]+Z ?")
NOISE = re.compile(r"post job cleanup|##\[(end|start)-action|^\[command\]|git config|git version|safe\.directory"
                   r"|cleaning up orphan|removing (ssh|http)|copying '|temporarily overriding|^##\[group\]|^##\[endgroup\]",
                   re.IGNORECASE)
ERRORISH = re.compile(r"error|fail|exception|traceback|assert|✕|✗|panic|fatal|cannot|not found|expected", re.IGNORECASE)


def fix_text(line):
    try:                                   # undo garbled UTF-8 (e.g. "â" instead of a check mark)
        return line.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return line


def readable_log(path):
    """The useful part of a saved log: error lines from earlier, then the end of the
    failing step, without timestamps and without GitHub's cleanup noise."""
    raw = gzip.open(path, "rt", encoding="utf-8", errors="replace").read()
    earlier, _, tail = raw.partition("----- last lines -----")
    clean = lambda ls: [fix_text(STAMP.sub("", l)) for l in ls]
    tail = clean(tail.splitlines())
    cut = next((i for i, l in enumerate(tail) if "post job cleanup" in l.lower()), len(tail))
    tail = [l for l in tail[:cut] if l.strip() and not NOISE.search(l)]
    errs, seen = [], set()
    for l in clean(earlier.splitlines()):
        key = l.strip()[:80]
        if key and ERRORISH.search(l) and not NOISE.search(l) and key not in seen:
            seen.add(key)
            errs.append(l)
    out = []
    if errs:
        out += ["[error-looking lines from earlier in the log]"] + errs[-15:] + [""]
    out += ["[end of the failing step]"] + tail[-25:]
    return out


def coarse(label):
    return "code" if label.startswith("code") else label


if A.who:
    col = f"label_{A.who}"
    pool = rows
    if A.sample:
        pool = [rows[i] for i in sorted(random.Random(7).sample(range(len(rows)), min(A.sample, len(rows))))]
    todo = [r for r in pool if not r[col]]
    print(f"{len(pool) - len(todo)} of {len(pool)} already labelled by {A.who}. {len(todo)} to go.\n")
    for k, r in enumerate(todo, 1):
        print("=" * 90)
        print(f"[{k}/{len(todo)}]  {r['repository']}   job: {r['job_name']}")
        print(f"Failed step: {r['failed_steps'] or '(none: the job stopped without a failed step)'}")
        url = f"https://github.com/{r['repository']}/runs/{r['job_id']}"
        print(f"Full log:    {url}")
        print("-" * 90)
        path = r["log_file"]
        if os.path.exists(path):
            for line in readable_log(path):
                print("  " + line[:160])
        else:
            print("  (log file not found)")
        print("-" * 90)
        while True:
            ans = input("1 test  2 build  3 lint  4 dependency  5 infra  0 unclear  o open on GitHub  s skip  q quit > ").strip().lower()
            if ans == "o":
                webbrowser.open(url)
                continue
            if ans in LABELS:
                r[col] = LABELS[ans]
                save()
                break
            if ans == "s":
                break
            if ans == "q":
                print("Saved. Run the same command again to continue.")
                raise SystemExit
    print("All done. Saved to", FILE)

if A.report:
    both = [r for r in rows if r["label_suha"] and r["label_ekemini"]]
    any_ = [r for r in rows if r["label_suha"] or r["label_ekemini"]]
    if not any_:
        raise SystemExit("No job has been labelled yet.")
    print(f"Labelled by Ekemini: {sum(1 for r in rows if r['label_ekemini'])}   "
          f"by Suha: {sum(1 for r in rows if r['label_suha'])}   by both: {len(both)}   of {len(rows)}\n")

    if both:
        a = [coarse(r["label_suha"]) for r in both]
        b = [coarse(r["label_ekemini"]) for r in both]
        n = len(both)
        po = sum(x == y for x, y in zip(a, b)) / n
        ca, cb = collections.Counter(a), collections.Counter(b)
        pe = sum(ca[c] * cb[c] for c in set(a) | set(b)) / (n * n)
        kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
        print(f"Agreement on the {n} jobs both labelled: {po:.1%}   Cohen's kappa: {kappa:.2f}")
        dis = [r for r, x, y in zip(both, a, b) if x != y]
        if dis:
            print(f"{len(dis)} jobs to discuss (you disagreed; left out of the tool check until you agree):")
            for r in dis[:30]:
                print(f"  job {r['job_id']}  {r['repository']}: Suha={r['label_suha']}  Ekemini={r['label_ekemini']}")
        print()

    # one human label per job: agreed label if both labelled, else whoever labelled it
    human = []
    for r in any_:
        s_, e_ = r["label_suha"], r["label_ekemini"]
        if s_ and e_ and coarse(s_) != coarse(e_):
            continue
        h = coarse(e_ or s_)
        if h != "unclear":
            human.append((coarse(r["tool_label"]), h))
    unclear = sum(1 for r in any_ if "unclear" in (r["label_suha"], r["label_ekemini"]))
    print(f"Marked unclear: {unclear} ({unclear / len(any_):.0%} of labelled jobs)")
    print(f"Tool vs. human label ({len(human)} jobs):")
    print(f"  {'type':16s}{'precision':>11s}{'recall':>9s}   (precision = when the tool says X, how often it is X)")
    for c in sorted({h for _, h in human} | {t for t, _ in human}):
        tp = sum(t == c and h == c for t, h in human)
        said = sum(t == c for t, _ in human)
        real = sum(h == c for _, h in human)
        prec = f"{tp / said:.0%}" if said else "-"
        rec = f"{tp / real:.0%}" if real else "-"
        print(f"  {c:16s}{prec:>11s}{rec:>9s}")
    code = [(t, h) for t, h in human if t == "code"]
    if code:
        p = sum(h == "code" for _, h in code) / len(code)
        print(f"\n  Code precision {p:.0%}  ->  {'ACCEPTED (>= 85%)' if p >= 0.85 else 'rules need fixing (< 85%)'}")