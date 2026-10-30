"""Names of the BPI 2015 activity codes, and which name carries the unmatched events.

The analysis uses activity codes (concept:name).  In the public logs some codes carry
two different English names (attribute activityNameEN).  For every activity of the
alphabet, this script counts

* the events of each (English, Dutch) name pair in the five logs (names.csv), and
* per municipality and name, the exposed cases and the cases with an unmatched event
  of the code in the selected alignment (cases_by_name.csv).  A case is assigned to a
  name when all its events of the code have that name; cases with both names are
  counted under "both names".

It checks that, per municipality and activity, the counts summed over the names equal
the shared counts n_i(e) (executed_cases) and a_i(e) (log_move_cases) of the run.

This is a central inspection of the public logs after the federated analysis.  The
name-level counts are not part of the shared summaries; in a federation, each
organization would have to compute and share them as additional counts.

Usage (from the repository root; the logs as described in data/README.md):
  python additional_checks/activity_names_bpi2015.py <code/0 run> --out runs/activity_names_bpi2015
  python additional_checks/activity_names_bpi2015.py <run> --config configs/bpi2015/code_0.yaml --out ...

<run> is a run folder of local_step.py with case_details_<j>.csv.gz and local_<j>.csv.
Without --config, the configuration saved in the run folder is used.
"""

import argparse
import csv
import gzip
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import yaml

BOTH = "both names"


def require(condition, message):
    """Stop with an error (unlike assert, this also works with python -O)."""
    if not condition:
        raise SystemExit(message)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_config(run, config):
    if config is not None:
        path = Path(config).resolve()
        return yaml.safe_load(path.read_text(encoding="utf-8")), path.parent
    info = json.loads((run / "prepare_info.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    return cfg, (run / info["config_base"]).resolve()


def read_names(path, activity_key, alphabet):
    """Per case identifier: {code: [English names of its events]}; and an event counter."""
    per_case, events = {}, Counter()
    current = defaultdict(list)
    for _, el in ET.iterparse(path):
        tag = el.tag.split("}")[-1]
        if tag == "event":
            a = {x.get("key"): x.get("value") for x in el if x.get("key")}
            code = a.get(activity_key)
            if code in alphabet:
                current[code].append(a.get("activityNameEN"))
                events[(code, a.get("activityNameEN"), a.get("activityNameNL"))] += 1
            el.clear()
        elif tag == "trace":
            cid = next(
                (x.get("value") for x in el if x.tag.split("}")[-1] == "string" and x.get("key") == "concept:name"),
                None,
            )
            require(cid is not None and cid not in per_case, f"{path}: missing or repeated case identifier {cid}")
            per_case[cid] = current
            current = defaultdict(list)
            el.clear()
    return per_case, events


def split(value):
    return [x for x in (value or "").split("|") if x]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="run folder of local_step.py (code/0)")
    ap.add_argument("--config", type=Path, help="configuration with the log paths (default: the run's)")
    ap.add_argument("--out", type=Path, required=True, help="output folder")
    a = ap.parse_args()
    run = a.run.resolve()
    cfg, base = load_config(run, a.config)
    activity_key = cfg["input"].get("activity", "concept:name")
    orgs = sorted({s["organization"] for s in cfg["sources"]})

    events = Counter()
    exposed, unmatched = Counter(), Counter()
    alphabet = None
    for j, org in enumerate(orgs, start=1):
        with open(run / f"local_{j:03d}.csv", newline="", encoding="utf-8") as f:
            local = {r["element"]: r for r in csv.DictReader(f)}
        alphabet = alphabet or sorted(local)
        require(sorted(local) == alphabet, f"{org}: another alphabet")
        names = {}
        for i, spec in enumerate(cfg["sources"]):
            if spec["organization"] != org:
                continue
            path = (base / spec["path"]).resolve()
            require(path.is_file(), f"Event log not found: {path}")
            if spec.get("sha256"):
                require(sha256(path) == spec["sha256"].lower(), f"SHA-256 mismatch: {path}")
            per_case, ev = read_names(path, activity_key, set(alphabet))
            events.update(ev)
            names.update({(i, cid): v for cid, v in per_case.items()})
        seen = 0
        with gzip.open(run / f"case_details_{j:03d}.csv.gz", "rt", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                source, org_of_case, cid = json.loads(row["case_uid"])
                require(org_of_case == org, f"case {row['case_uid']} in the details of {org}")
                require((source, cid) in names, f"case {row['case_uid']} not in the event log")
                seen += 1
                um = {x.rsplit(":", 1)[0] for x in split(row["unmatched"])}
                for code in split(row["executed"]):
                    found = set(names[(source, cid)].get(code, []))
                    require(found, f"case {row['case_uid']}: {code} executed but not in the log")
                    key = next(iter(found)) if len(found) == 1 else BOTH
                    exposed[(code, org, key)] += 1
                    unmatched[(code, org, key)] += int(code in um)
        require(seen == len(names), f"{org}: {seen} case details, {len(names)} cases in the log")
        for e, r in local.items():
            n = sum(v for (c, o, _), v in exposed.items() if c == e and o == org)
            u = sum(v for (c, o, _), v in unmatched.items() if c == e and o == org)
            require(
                (n, u) == (int(r["executed_cases"]), int(r["log_move_cases"])),
                f"{org}, {e}: name counts {n}, {u} differ from the shared counts",
            )

    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "names.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["element", "name_en", "name_nl", "events"])
        for (code, en, nl), n in sorted(events.items(), key=lambda x: (x[0][0], -x[1], x[0][1])):
            w.writerow([code, en, nl, n])
    with open(a.out / "cases_by_name.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["element", "organization", "name_en", "exposed_cases", "unmatched_cases"])
        for key in sorted(exposed):
            w.writerow([*key, exposed[key], unmatched[key]])
    two = sorted({c for c, _, _ in events if sum(x == c for x, _, _ in events) > 1})
    print(f"{len(alphabet)} activities; codes with more than one name: {', '.join(two) or 'none'}")
    print(f"Name counts agree with the shared counts of all {len(orgs)} organizations -> {a.out}")


if __name__ == "__main__":
    main()
