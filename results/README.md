# Results

Result tables of the experiments reported in the paper. Case-level results and complete
alignments are not included; the scripts recreate them from the public event logs.
`python verify_results.py` checks the main numbers of the paper against these files.

In all tables an activity is called an *element*. In a profile, `mu` is the pooled
rate, `sigma` the spread v(e), `p_value` and `test` the homogeneity test, `J` the number
of assessable activities, `H` and `L` the organizations with a high or a low local
rate, `label` the label and `descriptor = unequal` the unequal mark.

## BPI 2012 (`bpi2012/`)

| File | Content |
|---|---|
| `certification.csv` | Certification of the 51 activity-edit pairs (selection seeds 0-4) |
| `summary/recovery.csv` | The 600 target assessments of the 300 controlled runs: designed, observed and realized-reference labels, binomial prediction and attribution shares |
| `summary/recovery_by_target.csv`, `summary/recovery_by_type.csv` | Recovery per design target, with Clopper-Pearson intervals, and per federation type |
| `summary/non_target_labels.csv` | Labels of the unedited activities in every run |
| `summary/paired_fitness.csv`, `summary/paired_fitness_by_type.csv` | Differences of mean trace fitness, log fitness and ETC precision between E_split and E_common, per organization |
| `summary/random_assignment_summary.csv` | False organization-specific labels in the 1,000 random partitions per federation type |
| `controlled/local_counts.csv.gz` | The local count tables of all organizations in the 300 controlled runs (columns `federation_type`, `seed`, `design`, `organization` added) |
| `controlled/profiles.csv.gz` | The federated profiles of the 300 controlled runs |
| `controlled/organization_metrics.csv.gz` | Local summary values of every organization (cases, fitness sums, precision for E designs, timing) |
| `threshold_grid/` | Labels of the design targets on the threshold and significance-level grid, compared with the rule applied to the realized injection counts |
| `random_assignment/pooled_counts.csv` | Counts of the 9,161 evaluation cases aligned once |
| `random_assignment/partitions.csv.gz` | The 6,000 random partitions: false organization-specific label, unequal mark, tests used |
| `random_assignment/threshold_grid_flags.csv.gz`, `random_assignment/threshold_grid_summary.csv` | The same partitions on the threshold and significance-level grid |
| `random_assignment/per_element_calibration.csv` | Per activity and federation type: share of partitions with p < 0.05 and with p < alpha/J |

The files in `controlled/` and `random_assignment/` collect the per-run outputs of
`run_bpi2012.py` (for example `local_<organization>.csv`, `profile.csv` and
`organization_metadata.json` of each run) in one table each.

## BPI 2015 (`bpi2015/`)

`conditions.csv` lists the 13 conditions and their folders. Each folder contains:

| File | Content |
|---|---|
| `local_001.csv` ... `local_005.csv` | The count tables shared by the five municipalities (BPIC15_1 ... BPIC15_5) |
| `organization_summary.csv` | Local summary values: cases, events, share of events outside the alphabet, mean trace fitness, log fitness, ETC precision (code/0 only), equal-timestamp and date-only shares, alignment time |
| `profile/profile.csv` | The federated profile |
| `profile/local_rates.csv` | Local rates with Wilson intervals, and the secondary rates (model moves, not-enabled share, log moves per exposed case) |
| `profile/threshold_grid.csv`, `profile/threshold_grid_summary.csv` | Labels on the threshold and significance-level grid |
| `profile/denominator_variant.csv` | Labels with rates over all cases instead of exposed cases |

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
