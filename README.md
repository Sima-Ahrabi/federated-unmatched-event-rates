# Federated comparison of activity-level unmatched-event rates

Code, fixed inputs and result tables for the paper

> Sima Sarv Ahrabi, Emilio Incerto, Andrea Vandin.
> *Federated Comparison of Activity-Level Unmatched-Event Rates Against a Shared Reference Model.*

Several organizations align their own complete cases with the same Petri net, using
the same event-order rule and alignment-selection policy. Each organization shares
only activity-level counts: for every activity, the number of cases that contain it
and the number of these cases with at least one unmatched event. An aggregator checks
the shared summaries, computes the rates, applies a homogeneity test and fixed
thresholds, and labels every activity as *organization-specific*, *systematic*,
*moderate*, *stable* or *not assessable*. Raw events, traces and alignments stay with
the organizations.

## Repository structure

| Path | Content |
|---|---|
| `fedexp/` | Python package: reading logs and event orders (`data.py`), alignments and case-level indicators (`diagnosis.py`, `canonical.py`, `stack.py`), federated profile and labelling rule (`protocol.py`), controlled designs and certification (`benchmark.py`, `certification.py`), shared helpers (`workflow.py`) |
| `local_step.py` | Federated workflow on BPI 2015: `prepare` (coordinator), `local` (one process per municipality), `finalize` (aggregator) |
| `aggregator.py` | Checks of the local summaries and the federated profile |
| `robustness_rule.py` | Robustness of the BPI 2015 findings across the 13 conditions |
| `run_bpi2012.py` | BPI 2012: certification, controlled experiments, random-assignment control |
| `additional_checks/` | BPI 2015 random-assignment control, local versus pooled alignments, consistency of the stored BPI 2012 results, silent moves |
| `configs/bpi2015/` | The 13 BPI 2015 conditions (event order / selection seed) |
| `data/` | Reference models, BPI 2012 split and case lists, selected targets, SHA-256 of the event logs ([data/README.md](data/README.md)) |
| `results/` | Result tables of the paper ([results/README.md](results/README.md)) |
| `verify_results.py` | Checks the main numbers of the paper against `results/` (no alignment) |
| `tests/` | Unit tests on small synthetic models |

In the code and in the output files an activity is called an *element*. Other names:
`log_move_cases` = a_i(e) (cases with an unmatched event), `executed_cases` = n_i(e)
(exposed cases), `sigma` = spread v(e), `descriptor = unequal` = unequal mark,
`tie_salt` = selection seed.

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
profiles from the stored count tables and checks the numbers of the paper's tables.

## Reproduce the experiments

Download the event logs as described in [data/README.md](data/README.md). The scripts
check the SHA-256 of every input file. Outputs are written to `runs/`.

### BPI 2012: controlled experiments (RQ1, RQ3) and random assignment (RQ2)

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

### BPI 2015: five municipalities (RQ4, RQ5)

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
```

## Paper and result files

| Paper | Files in `results/` |
|---|---|
| Certification of activity-edit pairs | `bpi2012/certification.csv` |
| RQ1, table of controlled designs and recovery | `bpi2012/summary/recovery*.csv`, `bpi2012/summary/non_target_labels.csv` |
| RQ1, threshold grid | `bpi2012/threshold_grid/` |
| RQ2, random assignment on BPI 2012 | `bpi2012/random_assignment/`, `bpi2012/summary/random_assignment_summary.csv` |
| RQ3, equal fitness | `bpi2012/summary/paired_fitness*.csv` |
| RQ4, table of BPI 2015 findings | `bpi2015/<condition>/profile/profile.csv`, `bpi2015/robustness/` |
| RQ5, table of fitness and changed labels | `bpi2015/<condition>/organization_summary.csv` and `profile/profile.csv` |
| Random assignment on BPI 2015 | `additional_checks/random_assignment_bpi2015/` |
| Local versus pooled alignments | `additional_checks/local_vs_pooled/`, `additional_checks/bpi2012_consistency.json` |

## Data

The BPI Challenge 2012 and 2015 event logs are public (see [data/README.md](data/README.md))
and are not included in this repository. Please cite the paper and the original
datasets when you use these materials.
