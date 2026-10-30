# Federated comparison of activity-level conformance across organizations

Code, fixed inputs and result tables for the paper *Federated Comparison of
Activity-Level Conformance Across Organizations* (under review).

Several organizations align their own complete cases with the same Petri net, using
the same event-order rule and alignment-selection policy. Each organization shares
only activity-level counts: for every activity, the number of cases that contain it
and the number of these cases whose selected alignment has at least one log move on
the activity. The share of such cases is the *mismatch rate* of the activity. An
aggregator checks the shared summaries, computes the rates, applies a homogeneity test
and fixed thresholds, and labels every activity as *organization-specific*, *high
pooled rate*, *intermediate pooled rate*, *low pooled rate* or *not assessable*. Raw
events, traces and alignments stay with the organizations.

## Repository structure

| Path | Content |
|---|---|
| `fedexp/` | Python package: reading logs and event orders (`data.py`), alignments and case-level indicators (`diagnosis.py`, `canonical.py`, `stack.py`), federated profile and labelling rule (`protocol.py`), controlled designs and certification (`benchmark.py`, `certification.py`), shared helpers (`workflow.py`) |
| `local_step.py` | Federated workflow on BPI 2015: `prepare` (coordinator), `local` (one process per municipality), `finalize` (aggregator) |
| `aggregator.py` | Checks of the local summaries and the federated profile |
| `robustness_rule.py` | Label and high-rate membership retention of the BPI 2015 findings across the 13 conditions |
| `run_bpi2012.py` | BPI 2012: certification, controlled experiments, random-assignment control |
| `additional_checks/` | BPI 2015 random-assignment control, local versus pooled alignments, consistency of the stored BPI 2012 results, silent moves, checks of the reference models (empty-trace alignment, unique names), names of the BPI 2015 activity codes, pooled-rate ranges over the 13 BPI 2015 conditions, pairwise Welch baseline on the same activity measurements, held-out reference for BPI 2015 |
| `configs/bpi2015/` | The 13 BPI 2015 conditions (event order / selection seed) |
| `data/` | Reference models, BPI 2012 split and case lists, selected targets, SHA-256 of the event logs ([data/README.md](data/README.md)) |
| `results/` | Result tables of the paper ([results/README.md](results/README.md)) |
| `verify_results.py` | Checks the numbers of the paper against `results/` (no alignment) |
| `tests/` | Unit tests on small synthetic models |

In the code and in the output files an activity is called an *element*, and the three
pooled-rate labels keep their earlier names: `systematic` = high pooled rate,
`moderate` = intermediate pooled rate, `stable` = low pooled rate. Other names:
`log_move_cases` = a_i(e) (cases with at least one log move on the activity),
`executed_cases` = n_i(e) (cases that contain the activity; "exposed cases" in the
code), `violation_count` = a_i^pi(e), `omission_count` = a_i^omega(e),
`unmatched_count` = number of log moves on the activity ("unmatched events" in the
code), `sigma` = weighted standard deviation v(e), `descriptor = unequal` = unequal
mark, `tie_salt` = selection seed.

## Installation

The experiments were run with CPython 3.12.6 on Windows 11, PM4Py 2.7.17 and
cvxopt 1.3.3. The selected optimal alignment can depend on the software environment,
so use the exact versions in `requirements.txt`. The scripts stop if PM4Py or cvxopt
has another version. Every local manifest also contains a *selection canary* (a hash
of the alignments selected for fixed synthetic traces), which shows whether another
environment selects the same alignments.

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux or macOS:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The commands below use `python` for the Python of this environment.

## Check the reported results (no event logs needed)

```bash
python -m pytest -q
python verify_results.py
```

`verify_results.py` recomputes the 300 controlled BPI 2012 profiles and the 13 BPI 2015
profiles from the stored count tables and checks about 130 statements of the
paper: the tables, the certification and recovery details, the injection probabilities,
the high-rate organizations of every designed organization-specific target, the
threshold grid, the BPI 2015 findings across the 13 conditions, the random-assignment
controls, the local-pooled comparison, the reference models and the activity names. It
prints `OK` or `FAIL` for each statement and takes about one minute.

## Reproduce the experiments

Download the event logs as described in [data/README.md](data/README.md). The scripts
check the SHA-256 of every input file. Outputs are written to `runs/`.

### BPI 2012: controlled experiments (RQ2-RQ4) and random assignment (RQ2)

```bash
python run_bpi2012.py certify
python run_bpi2012.py targets
python run_bpi2012.py controlled --type B2 --seed 101   # every type B2 B4 B8 U2 U4 U8 and seed 101-110
python run_bpi2012.py align-evaluation
python run_bpi2012.py random-assignment --type B2       # every type B2 B4 B8 U2 U4 U8
python run_bpi2012.py threshold-grid
python run_bpi2012.py summarize
```

`targets` checks that the certification gives the targets in `data/bpi2012/targets.json`.
The controlled runs simulate the local and aggregation steps in one program.

### BPI 2015: five municipalities (RQ4)

For each configuration in `configs/bpi2015/`:

```bash
python local_step.py prepare configs/bpi2015/code_0.yaml      # prints the run folder
python local_step.py local <run folder> --organization BPIC15_1
# ... the same for BPIC15_2, BPIC15_3, BPIC15_4 and BPIC15_5 (separate processes, any order)
python local_step.py finalize <run folder>
```

Then, with the 13 completed run folders:

```bash
python robustness_rule.py --primary code/0 code/0=<run> code/1=<run> ... day-random-502/0=<run> --out runs/robustness
```

The condition names are `code/0`-`code/4`, `source/0`-`source/4`, `day-code/0`,
`day-random-501/0` and `day-random-502/0`. In the experiments, the alignments of one
condition took about 1 hour (code order) to 17 hours (random order within a date) in
total; the five municipalities can run in parallel.

### Additional checks

```bash
python additional_checks/random_assignment_bpi2015.py --code-run <code/0 run> --source-run <source/0 run> --out runs/random_assignment_bpi2015
python additional_checks/local_vs_pooled.py configs/bpi2015/code_0.yaml --original <code/0 run> --out runs/local_vs_pooled
python additional_checks/bpi2012_consistency.py runs/bpi2012 --out runs/bpi2012_consistency.json
python additional_checks/silent_moves.py --bpi2012 runs/bpi2012 --bpi2015 runs --out runs/silent_moves.json
python additional_checks/reference_models.py --out runs/reference_models.json
python additional_checks/activity_names_bpi2015.py <code/0 run> --out runs/activity_names_bpi2015
python additional_checks/bpi2015_rate_ranges.py --results results/bpi2015 --out runs/bpi2015_rate_ranges.csv
python additional_checks/pairwise_baseline.py --out runs/pairwise_baseline
python additional_checks/heldout_reference_bpi2015.py --config configs/bpi2015/code_0.yaml --out runs/heldout_bpi2015
python additional_checks/heldout_original_model.py <code/0 run> --heldout runs/heldout_bpi2015
```

`reference_models.py` reads only the two PNML files. It checks the model requirements
of the method (unique place and transition names for the selection policy, one visible
transition per activity, ordinary arcs) and computes the alignment of the empty trace in
two ways: with a shortest-path search that does not use PM4Py, and with the repository
code. `activity_names_bpi2015.py` reads the five public logs and the case details of
the code/0 run; it shows which English name of an activity code carries the log
moves. These name-level counts come from a central inspection of the public logs and
are not part of the shared summaries. `bpi2015_rate_ranges.py` needs only the stored
count tables.

`pairwise_baseline.py` applies Welch's t-test with Cohen's d to every pair of
organizations, using the same per-case measurement as the profile (a case that
contains the activity has a log move on it or not), with Bonferroni correction over all
activity-pair tests of a run. It is modelled on the statistical step of Brockhoff et al.
(2024); it does not decompose the net into subprocesses. Because the measurement is
binary, it needs only the stored count tables.

`heldout_reference_bpi2015.py` needs the five BPI 2015 logs. It splits each
municipality's cases into two halves (fixed seed), chooses the 30 activities and
discovers the model (IMf, noise 0.10) on the reference half only, checks the model
requirements, and computes the profile of the evaluation half in the primary
configuration (code order, selection seed 0). All rules are written to `rules.json`
before any log is read. An interrupted run continues with the same command. With
`--organization BPIC15_j`, the municipalities can be aligned in parallel (one process
each); a final run without `--organization` builds the profile.

`heldout_original_model.py` computes the evaluation half under the original model from
the case-level results of the main code/0 run (no alignment). It first checks that these
results reproduce the stored count tables. Together, the two scripts separate the effect
of using half of the cases from the effect of the reference model.

## Fitness values

The deviation count D (log moves and visible model moves) and the number of silent
model moves Q are counted directly from the moves of each selected alignment, and
D(<>) and Q(<>) from the selected alignment of the empty trace. Trace fitness is
1 - D / (|trace| + D(<>)), and 1 when this denominator is zero. Fitness values (trace,
local log and federation) are reported only when every selected alignment, including
the empty-trace alignment, has Q < K = 10,000; otherwise they are `null`, the local
summary sets `fitness_valid` to `false` with a reason, and the federation fitness is
withheld. The activity counts and labels do not depend on this condition. In all
reported experiments Q is at most 119 and D(<>) is 2 (BPI 2012) or 3 (BPI 2015), so
these rules give the same values as PM4Py's trace fitness.

## Paper and result files

| Paper | Files in `results/` |
|---|---|
| Certification of activity-edit pairs | `bpi2012/certification.csv` |
| RQ2, table of controlled designs and recovery | `bpi2012/summary/recovery*.csv`, `bpi2012/summary/non_target_labels.csv`, `bpi2012/controlled/` |
| Injection (edit probabilities, edited organizations) | `bpi2012/controlled/injection_summary.csv.gz` |
| RQ2, random assignment on BPI 2012 | `bpi2012/random_assignment/`, `bpi2012/summary/random_assignment_summary.csv` |
| RQ3, equal fitness | `bpi2012/summary/paired_fitness*.csv` |
| RQ4, threshold grid on BPI 2012 | `bpi2012/threshold_grid/` |
| RQ4, table of BPI 2015 findings | `bpi2015/<condition>/local_*.csv` and `profile/`, `bpi2015/robustness/`, `additional_checks/bpi2015_rate_ranges.csv` |
| RQ4, robustness table of the BPI 2015 findings | `bpi2015/<condition>/profile/profile.csv` (labels and high-rate municipalities in the 13 conditions), `additional_checks/heldout_bpi2015/profile/profile.csv` (new reference) |
| RQ4, activity names of the BPI 2015 findings | `additional_checks/activity_names_bpi2015/` |
| RQ4, fitness per municipality and changed labels under each event order | `bpi2015/<condition>/organization_summary.csv` and `profile/profile.csv` |
| RQ2, random assignment on BPI 2015 | `additional_checks/random_assignment_bpi2015/` |
| RQ1, local versus pooled alignments | `additional_checks/local_vs_pooled/`, `additional_checks/bpi2012_consistency.json` |
| RQ3, pairwise Welch baseline | `additional_checks/pairwise_baseline/` |
| RQ4, reference learned from separate cases (BPI 2015) | `additional_checks/heldout_bpi2015/`, `additional_checks/heldout_bpi2015/original_model_on_evaluation_half/` |
| Fitness condition Q < K, empty-trace alignment | `additional_checks/silent_moves.json`, `additional_checks/reference_models.json` |

## Data

The BPI Challenge 2012 and 2015 event logs are public (see [data/README.md](data/README.md))
and are not included in this repository. Please cite the paper and the original
datasets when you use these materials.

## Documentation update of this release

No code that computes alignments, counts, profiles or labels was changed, and no
result file was changed. The README files and the docstring of `aggregator.py` now use
the terms of the paper and describe the aggregator checks exactly; `verify_results.py`
also checks the robustness table of the BPI 2015 findings (label and high-rate
municipalities in the 13 conditions and with the new reference).

## Changes in version 1.1.0

The result tables in `results/` were produced with version 1.0.0. Version 1.1.0 changes:

- Fitness: D and Q are counted from the moves of each selected alignment instead of
  `floor(cost / 10000)`; a zero denominator gives fitness 1 (as in the paper) at trace,
  local and federation level; fitness is withheld when Q >= K (see "Fitness values").
  For the reported experiments the values are unchanged (Q <= 119, D(<>) = 2 or 3).
- The binomial prediction of the designed labels (`predicted_probability`) and the
  Clopper-Pearson intervals of the recovery counts were removed. The prediction drew
  counts from all exposed cases, whereas the injection edits the eligible cases, so it
  was not a prediction under the actual design; and the 600 assessments share cases and
  partitions, so one binomial interval per target is not justified. The corresponding
  columns were removed from `summary/recovery*.csv`; no other value in these files changed.
  The recovery counts are reported as descriptive counts.
- New tests: `tests/test_fitness_boundaries.py`.
- New checks: `additional_checks/pairwise_baseline.py` (results in
  `results/additional_checks/pairwise_baseline/`) and
  `additional_checks/heldout_reference_bpi2015.py` with `additional_checks/heldout_original_model.py`
  (results in `results/additional_checks/heldout_bpi2015/`, run with version 1.1.0), with tests.
