# Culprit-Aware Routing of CI Failures

**COIS-3060H Software Processes, Deliverable 3: Concrete Progress** · Suha Qazi, Ekeminiabasi Udodong

When a GitHub Actions build fails, our tool decides **whether it is a code failure** (Stage 1) and, if so, **who is most likely to fix it** (Stage 2). Our study asks who fixes failures today (RQ1), whether we can rank the real fixer first (RQ2), and how much time routing would save (RQ3).

## 1. What is implemented

The full pipeline runs end to end on a sample. Each script reads the previous one's output.

| Script | What it does | Tools |
|---|---|---|
| `collect_logs.py` | Picks random eligible repositories from GHARuns and downloads their failed-job logs before GitHub deletes them | GitHub REST API, DuckDB |
| `label_failures.py` | **Stage 1:** labels each failed job as test, build, lint, dependency or infrastructure, once from the step name and once from the log, and compares the two | Regex rules, Cohen's kappa |
| `check_labels.py` | Manual check: two of us label a random sample by hand (tool's guess hidden), then measure the rules' precision and recall | Cohen's kappa |
| `build_episodes.py` | Builds failure episodes (first red run → next green run) and finds who broke the build (culprit) and who fixed it (fixer) | DuckDB, git (blobless clones) |
| `rank_fixers.py` | **Stage 2:** ranks candidate developers for each failure and compares a model with simple rules | scikit-learn logistic regression |
| `route_demo.py` | Shows the message our tool would post for a real failure it has never seen, then reveals who really fixed it | - |

## 2. Data, filtering and initial results

**Data.** GHARuns (Zenodo 23458821): 130M GitHub Actions runs from 47,695 repositories, Feb-Sep 2026, plus the failure logs we downloaded.

**Filtering** (each step and its reason):
- **Repositories:** not forks, not archived, at least 3 human commit authors, so that "someone else fixed it" is possible. Picked at random.
- **Runs:** `push` and `pull_request` only, since those are the events tied to a developer's commit.
- **Logs:** only the last 85 days, because GitHub deletes logs after 90. We stopped at Cochran's sample size (385; 95% confidence, ±5%), with at most 10% from any one repository so no project dominates.
- **Episodes for RQ1/RQ2:** only failures fixed by a human with a new commit. A rerun that turns green on the same commit means nobody fixed anything (likely flaky), so it has no "fixer".

**Sample:** 13 repositories - 1,434 failed jobs - 1,280 logs - 3,277 episodes (1,578 fixed by a human).

**Stage 1, failure types:** test 54%, build 12%, infrastructure 11%, lint 5%, dependency 2%, unknown 16%. The step name and the log give the same label only **64.5%** of the time (κ = 0.17, weak), so the labels are not trustworthy yet (see Section 3).

**RQ1, who fixes failures (partly addressed, sample only):** on pushes, **40%** of failures are fixed by someone other than the person who broke the build (314 episodes, median 4.5 h to fix). On pull requests this is 18%; the PR author fixes 82% (1,264 episodes, median 8.3 h). In 16% of episodes the breaking commits come from more than one author.

**RQ2, ranking the fixer (partly addressed, sample only).** Trained on the earliest 70% of each repository's episodes and tested on the latest 30% (480 episodes, 106 pushes):

| Method | Push top-1 | Push top-3 | PR top-1 | PR top-3 |
|---|---|---|---|---|
| Rule: person who broke it | 51% | 68% | 82% | 90% |
| Rule: most commits to the changed files | 40% | 61% | 35% | 66% |
| Rule: most active in the repository | 33% | 58% | 28% | 50% |
| **Model: logistic regression** | **57%** | **74%** | 80% | 91% |

The model beats the best rule on pushes. On PRs, "the PR author" is already hard to beat. **RQ3** (time saved) needs the GitHub App and has not started.

## 3. Challenges and how we address them

- **Logs disappear after 90 days.** Only the last weeks of GHARuns still have logs. Dr. Ghaleb ran our collection script on the full data and has shared the result with us.
- **Failure-type labels are uncertain** (64.5% agreement). We label **196** failed jobs by hand (Cochran, 95% confidence, ±7%), each of us separately, then measure our agreement (Cohen's kappa) and the rules' precision. Target: ≥ 85% precision on code failures. [Labelling is in progress.]
- **Infrastructure failures are nobody's code.** The demo first routed one to a developer, so we added a Stage-1 gate: only code failures reach the ranker.
- **The real fixer is sometimes not a candidate.** Candidate coverage on pushes is 83%, so 17% of failures can never be ranked correctly.
- **Small push test set (106 episodes).** The 6-point gain over the best rule still needs a significance test.
- **Privacy.** Developers are real people. All emails in `data/sample/` are replaced by ids (`dev_001`, …), and the demo hides names.

## 4. Changes for next steps

- **Data:** run the same scripts on Dr. Ghaleb's full collection instead of our 13-repository sample, then report RQ1 and RQ2 on it.
- **Stage 1:** fix the rules using the 196 hand labels. If they stay under 85% precision, train a small classifier on those labels instead.
- **Stage 2:** widen the candidate list, add CODEOWNERS, `git blame` and text-similarity signals, rely less on "who broke it", and test significance. Report push and PR results separately, since they behave differently.
- **RQ3:** build the GitHub App and run the controlled trial.

## 5. Generative AI use

We used Claude to: help write and debug the Python scripts; choose and check the statistical methods (Cochran's formula, Cohen's kappa, the train/test split); and edit this report. We ran every script ourselves, checked the results against the scripts' output, and are responsible for all content.

---

## Repository layout and how to run

```
scripts/        the pipeline (run in the order of Section 1)
data/sample/    our sample's data, developer emails replaced by ids
tools/          make_sample.py, which builds data/sample/ with emails masked
requirements.txt
```

```
pip install -r requirements.txt
cd data/sample
python3 ../../scripts/route_demo.py          # the demo, runs from the sample data alone
```

(Run `label_failures.py` in a copy of `data/sample/`: it rewrites `manual_check_sample.csv`, which holds our hand labels.)

To rerun everything from scratch: download `runs.parquet` from GHARuns, set `GITHUB_TOKENS` (public read-only), then run `collect_logs.py --mode sample`, `label_failures.py`, `build_episodes.py runs.parquet` and `rank_fixers.py` in one folder. `runs.parquet` and the git clones are not included (too large); each script's header explains its inputs and outputs.

---

## Changes after Deliverable 3

Deliverable 3 (submitted Nov 29) is saved as the tag `deliverable-3`. Work after it:

- `scripts/check_labels.py`: added `--sample N` so the second labeller can label a fixed random subset of the 196 jobs; the report now measures agreement (Cohen's kappa) on the jobs both of us labelled, and rule precision on all labelled jobs.
- `data/sample/manual_check_sample.csv`: manual labels (Suha: random 50; Ekemini: all 196).