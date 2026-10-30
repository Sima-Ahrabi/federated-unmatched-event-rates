# Results

Result tables of the experiments reported in the paper. Case-level results and complete
alignments are not included; the scripts recreate them from the public event logs.
`python verify_results.py` checks the main numbers of the paper against these files.

In all tables an activity is called an *element*. In a profile, `mu` is the pooled
rate, `sigma` the weighted standard deviation v(e), `p_value` and `test` the homogeneity test, `J` the number
of assessable activities, `H` and `L` the organizations with a high or a low local
rate, `label` the label and `descriptor = unequal` the unequal mark. The labels
`systematic`, `moderate` and `stable` are the paper's high, intermediate and low pooled
rate.

## BPI 2012 (`bpi2012/`)

| File | Content |
|---|---|
| `certification.csv` | Certification of the 51 activity-edit pairs (selection seeds 0-4) |
| `summary/recovery.csv` | The 600 target assessments of the 300 controlled runs: designed, observed and realized-reference labels and attribution shares |
| `summary/recovery_by_target.csv`, `summary/recovery_by_type.csv` | Recovery counts per design target and per federation type (descriptive counts; no interval, because the assessments share cases and partitions) |
| `summary/non_target_labels.csv` | Labels of the unedited activities in every run |
| `summary/paired_fitness.csv`, `summary/paired_fitness_by_type.csv` | Differences of mean trace fitness, log fitness and ETC precision between E_split and E_common, per organization |
| `summary/random_assignment_summary.csv` | False organization-specific labels in the 1,000 random partitions per federation type |
| `controlled/local_counts.csv.gz` | The local count tables of all organizations in the 300 controlled runs (columns `federation_type`, `seed`, `design`, `organization` added) |
| `controlled/profiles.csv.gz` | The federated profiles of the 300 controlled runs |
| `controlled/organization_metrics.csv.gz` | Local summary values of every organization (cases, fitness sums, precision for E designs, timing) |
| `controlled/injection_summary.csv.gz` | Injection of every target in every organization and run: cases, exposure, rate base, eligible cases u_i, edited cases, requested rate q (the edit probability is q b_i / u_i) |
| `threshold_grid/` | Labels of the design targets on the threshold and significance-level grid, compared with the rule applied to the realized injection counts |
| `random_assignment/pooled_counts.csv` | Counts of the 9,161 evaluation cases aligned once |
| `random_assignment/partitions.csv.gz` | The 6,000 random partitions: false organization-specific label, unequal mark, tests used |
| `random_assignment/threshold_grid_flags.csv.gz`, `random_assignment/threshold_grid_summary.csv` | The same partitions on the threshold and significance-level grid |
| `random_assignment/per_element_calibration.csv` | Per activity and federation type: share of partitions with p < 0.05 and with p < alpha/J |

The files in `controlled/` and `random_assignment/` collect the per-run outputs of
`run_bpi2012.py` (for example `local_<organization>.csv`, `profile.csv`,
`injection_summary.csv` and `organization_metadata.json` of each run) in one table each.

## BPI 2015 (`bpi2015/`)

`conditions.csv` lists the 13 conditions and their folders. Each folder contains:

| File | Content |
|---|---|
| `local_001.csv` ... `local_005.csv` | The count tables shared by the five municipalities (BPIC15_1 ... BPIC15_5) |
| `organization_summary.csv` | Local summary values: cases, events, share of events outside the alphabet, mean trace fitness, log fitness, ETC precision (code/0 only), equal-timestamp and date-only shares, alignment time |
| `profile/profile.csv` | The federated profile |
| `profile/local_rates.csv` | Local rates with Wilson intervals, and the secondary rates (model moves, not-enabled share, log moves per case containing the activity) |
| `profile/threshold_grid.csv`, `profile/threshold_grid_summary.csv` | Labels on the threshold and significance-level grid |
| `profile/denominator_variant.csv` | Labels with rates over all cases instead of cases containing the activity |

`robustness/` contains the robustness categories of the 30 activities over the 13
conditions.

## Additional checks (`additional_checks/`)

| File | Content |
|---|---|
| `random_assignment_bpi2015/summary.csv` | BPI 2015 random-assignment control: false organization-specific labels with the full rule and with thresholds only, per order and federation type |
| `random_assignment_bpi2015/partitions.csv.gz`, `calibration.csv.gz` | The 14,000 partitions and the asymptotic p-values per activity |
| `local_vs_pooled/report.json`, `pooled_counts.csv` | Local versus pooled alignments of the 5,649 BPI 2015 cases (primary configuration) and the pooled count table |
| `bpi2012_consistency.json` | Consistency of the stored BPI 2012 case results across runs |
| `silent_moves.json` | Largest number of silent moves in the selected alignments |
| `reference_models.json` | Both reference models: size, unique names, one visible transition per activity, ordinary arcs; alignment of the empty trace (D, Q) from a shortest-path search and from the repository code |
| `activity_names_bpi2015/names.csv` | English and Dutch names of each BPI 2015 activity code, with their numbers of events |
| `activity_names_bpi2015/cases_by_name.csv` | Per activity code, municipality and English name (code/0): cases containing the activity (`exposed_cases`) and cases with a log move on it (`unmatched_cases`); these add up to n_i(e) and a_i(e) |
| `bpi2015_rate_ranges.csv` | Pooled rate of every BPI 2015 activity in each of the 13 conditions, with the smallest and largest value over the ten timestamp-preserving and the three date-only conditions |
| `pairwise_baseline/` | Pairwise Welch tests with Cohen's d on the same activity measurements (Bonferroni over all activity-pair tests of a run): every test of BPI 2015 code/0, a summary per activity, and per run and design target of the 300 controlled BPI 2012 runs; `summary.json` holds the numbers of the paper |
| `heldout_bpi2015/` | Reference learned from separate cases: the fixed rules (`rules.json`), the split, the activity set, the new model and its checks, the count tables and profile of the evaluation half (code order, selection seed 0), the comparison with the eight code/0 findings; `original_model_on_evaluation_half/` holds the evaluation half under the original model and `decomposition.csv` (A: original model, all cases; B: original model, evaluation half; C: new model, evaluation half). Case-level details are not included |
