# Data

## Event logs (not included)

Download the public event logs from 4TU.ResearchData and save them under `data/raw/`
with these names. The scripts check the SHA-256 values listed in
`data/required_inputs.json` and stop if a file differs.

| File | Dataset | DOI |
|---|---|---|
| `data/raw/bpi2012/BPI_Challenge_2012.xes.gz` | BPI Challenge 2012 | [10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f](https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f) |
| `data/raw/bpi2015/BPIC15_1.xes` | BPI Challenge 2015, Municipality 1 | [10.4121/uuid:a0addfda-2044-4541-a450-fdcc9fe16d17](https://doi.org/10.4121/uuid:a0addfda-2044-4541-a450-fdcc9fe16d17) |
| `data/raw/bpi2015/BPIC15_2.xes` | BPI Challenge 2015, Municipality 2 | [10.4121/uuid:63a8435a-077d-4ece-97cd-2c76d394d99c](https://doi.org/10.4121/uuid:63a8435a-077d-4ece-97cd-2c76d394d99c) |
| `data/raw/bpi2015/BPIC15_3.xes` | BPI Challenge 2015, Municipality 3 | [10.4121/uuid:ed445cdd-27d5-4d77-a1f7-59fe7360cfbe](https://doi.org/10.4121/uuid:ed445cdd-27d5-4d77-a1f7-59fe7360cfbe) |
| `data/raw/bpi2015/BPIC15_4.xes` | BPI Challenge 2015, Municipality 4 | [10.4121/uuid:679b11cf-47cd-459e-a6de-9ca614e25985](https://doi.org/10.4121/uuid:679b11cf-47cd-459e-a6de-9ca614e25985) |
| `data/raw/bpi2015/BPIC15_5.xes` | BPI Challenge 2015, Municipality 5 | [10.4121/uuid:b32c6fe5-f212-4286-9774-58dd53511cf8](https://doi.org/10.4121/uuid:b32c6fe5-f212-4286-9774-58dd53511cf8) |

The files are used as downloaded (no preprocessing).

## Fixed inputs (included)

### BPI 2012 (`data/bpi2012/`)

- `split_manifest.csv`: the 13,087 cases (A and O activities with lifecycle `COMPLETE`)
  with their role: 3,926 reference cases (`training`) and 9,161 evaluation cases.
  The sorted case identifiers were shuffled with `numpy.random.default_rng(2026).permutation`;
  the first 30 % (3,926 cases, rounded down) are the reference cases.
- `reference_model.pnml`: Petri net discovered from the reference cases with the
  infrequent Inductive Miner of PM4Py (noise threshold 0.2); 17 visible activities.
- `clean_base_ids.txt`: the 8,022 evaluation cases that fit the reference model (the
  clean base of the controlled experiments).
- `certification_sample_ids.txt`: the 1,000 fitting reference cases used for the
  certification (`python run_bpi2012.py sample` recreates the list).
- `targets.json`: the targets of the designs selected from the certification table.

### BPI 2015 (`data/bpi2015/`)

- `reference_model.pnml`: Petri net discovered from all 5,649 cases of the five
  municipalities, projected on the 30 most frequent activities of the pooled log, with
  equal timestamps ordered by activity code, using the infrequent Inductive Miner
  (noise threshold 0.10). It has 30 visible and 75 silent transitions. The same cases
  are used for discovery and for the analysis (in-sample reference).

### Test data (`data/toy/`)

A small synthetic log and a sequence model used by the tests.
