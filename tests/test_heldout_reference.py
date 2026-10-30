"""The held-out reference check (additional_checks/heldout_reference_bpi2015.py) on small synthetic logs."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

import heldout_reference_bpi2015 as ho

ORGS = [f"BPIC15_{j}" for j in range(1, 6)]


def write_logs(tmp_path, cases_per_org=120):
    """Five municipalities follow a -> b -> (c | d) -> e -> f; in BPIC15_3, 30 % of the
    cases record e right after a, which the discovered model does not allow (the
    behaviour is too rare in the pooled reference half to pass the noise filter).  The
    rare activity x is not among the six most frequent activities."""
    rng = np.random.default_rng(4)
    paths = []
    for j, org in enumerate(ORGS, start=1):
        rows = []
        for i in range(cases_per_org):
            acts = ["a", "b", "c" if rng.random() < 0.5 else "d", "e", "f"]
            if org == "BPIC15_3" and rng.random() < 0.3:
                acts = ["a", "e", "b", acts[2], "f"]
            if rng.random() < 0.05:
                acts.insert(2, "x")
            for k, act in enumerate(acts):
                rows.append({"case_id": f"{org}-{i}", "activity": act,
                             "timestamp": f"2015-01-{1 + i % 28:02d}T{8 + k:02d}:00:00+01:00"})
        p = tmp_path / f"{org}.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        paths.append(p)
    cfg = {
        "name": "heldout_test",
        "sources": [{"path": p.name, "organization": org} for p, org in zip(paths, ORGS)],
        "input": {"case_id": "case_id", "activity": "activity", "timestamp": "timestamp", "order": "code"},
        "model": {"path": "unused.pnml"},
        "alignment": {"policy": "canonical", "tie_salt": 0, "lp_solver": "cvxopt", "variant_cache": True},
        "analysis": {"low": 0.05, "high": 0.1, "var": 0.05, "alpha": 0.05, "m_min": 30},
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_split_is_half_per_municipality_and_does_not_depend_on_input_order():
    from fedexp.data import Case

    cases = [Case(f"u{o}{i}", f"c{i}", o, ("a",)) for o in ("A", "B") for i in range(11)]
    one = ho.split_cases(cases)
    two = ho.split_cases(list(reversed(cases)))
    assert {o: (len(r), len(e)) for o, (r, e) in one.items()} == {"A": (5, 6), "B": (5, 6)}
    assert {o: [c.uid for c in r] for o, (r, _) in one.items()} == {o: [c.uid for c in r] for o, (r, _) in two.items()}


def test_activity_set_uses_counts_then_names():
    from fedexp.data import Case

    cases = [Case("1", "1", "o", ("b", "a", "c", "c")), Case("2", "2", "o", ("a", "b"))]
    chosen, _ = ho.choose_activities(cases, 2)
    assert chosen == ["a", "b"]  # a, b and c have 2 events each; ordered by name


def test_heldout_run_end_to_end(tmp_path):
    cfg = write_logs(tmp_path)
    out = tmp_path / "out"
    ho.main(["--config", str(cfg), "--out", str(out), "--activities", "6"])
    rules = json.loads((out / "rules.json").read_text())
    assert rules["split"]["seed"] == ho.SPLIT_SEED and rules["activity_set"]["size"] == 6
    split = pd.read_csv(out / "split_summary.csv")
    assert (split.reference_cases == split.cases // 2).all()
    assert sorted(pd.read_csv(out / "activity_set.csv").element) == ["a", "b", "c", "d", "e", "f"]
    check = json.loads((out / "model_check.json").read_text())
    assert check["discovery_reproduced"] and all(v is not False for v in check["requirements"].values())
    profile = pd.read_csv(out / "profile" / "profile.csv").set_index("element")
    assert profile.loc["e", "label"] == "organization-specific" and profile.loc["e", "H"] == "BPIC15_3"
    comparison = pd.read_csv(out / "comparison_with_primary.csv")
    assert len(comparison) == 8 and not comparison.in_heldout_activity_set.any()  # BPI 2015 codes are absent
    summary = json.loads((out / "summary.json").read_text())
    assert summary["heldout_findings"] == {"e": "organization-specific"}
    assert all(m["cases"] == 60 for m in summary["evaluation"])
    # restart with the same rules: nothing is aligned again, same profile
    before = (out / "profile" / "profile.csv").read_bytes()
    ho.main(["--config", str(cfg), "--out", str(out), "--activities", "6"])
    assert (out / "profile" / "profile.csv").read_bytes() == before
    # other rules in the same folder: stop
    with pytest.raises(SystemExit, match="other rules"):
        ho.main(["--config", str(cfg), "--out", str(out), "--activities", "5"])


def test_parallel_runs_give_the_same_profile(tmp_path, capsys):
    cfg = write_logs(tmp_path)
    one, par = tmp_path / "one", tmp_path / "par"
    ho.main(["--config", str(cfg), "--out", str(one), "--activities", "6"])
    # as in separate windows: some municipalities each, the model file is kept, not rewritten
    ho.main(["--config", str(cfg), "--out", str(par), "--activities", "6", "--organization", "BPIC15_1", "BPIC15_2"])
    assert not (par / "profile").exists() and "Not yet aligned" in capsys.readouterr().out
    model = (par / "reference_model.pnml").read_bytes()
    ho.main(["--config", str(cfg), "--out", str(par), "--activities", "6", "--organization", "BPIC15_3"])
    ho.main(["--config", str(cfg), "--out", str(par), "--activities", "6", "--organization", "BPIC15_4", "BPIC15_5"])
    assert (par / "reference_model.pnml").read_bytes() == model
    ho.main(["--config", str(cfg), "--out", str(par), "--activities", "6"])  # builds the profile only
    assert capsys.readouterr().out.count("already aligned, reused") >= 5
    assert (one / "profile" / "profile.csv").read_bytes() == (par / "profile" / "profile.csv").read_bytes()
    for j in range(1, 6):
        assert (one / f"local_00{j}.csv").read_bytes() == (par / f"local_00{j}.csv").read_bytes()


def test_original_model_control_separates_the_two_effects(tmp_path):
    """With the held-out model as the 'original' run, profile B must equal profile C exactly."""
    import heldout_original_model as hom
    from pm4py.objects.petri_net.importer import importer as pnml_in
    from fedexp.data import read_source
    from fedexp.diagnosis import signatures
    from fedexp.workflow import config

    cfg = write_logs(tmp_path)
    held = tmp_path / "held"
    ho.main(["--config", str(cfg), "--out", str(held), "--activities", "6"])
    c = config(cfg)
    net, im, fm = pnml_in.apply(str(held / "reference_model.pnml"))
    run = tmp_path / "run"
    run.mkdir()
    for j, spec in enumerate(c["sources"], start=1):
        cases, _ = read_source(tmp_path / spec["path"], spec, c["input"], j - 1)
        table, _, _, details = signatures(cases, net, im, fm, c["alignment"], details=True)
        table.to_csv(run / f"local_{j:03d}.csv", index=False)
        details.to_csv(run / f"case_details_{j:03d}.csv.gz", index=False)
    hom.main([str(run), "--heldout", str(held), "--stored", str(run)])
    out = held / "original_model_on_evaluation_half"
    for j in range(1, 6):
        b = pd.read_csv(out / f"local_00{j}.csv")
        h = pd.read_csv(held / f"local_00{j}.csv")
        for col in ("executed_cases", "log_move_cases", "unmatched_count", "omission_count", "n_cases"):
            assert b[col].tolist() == h[col].tolist()
    B = pd.read_csv(out / "profile.csv").set_index("element")
    C = pd.read_csv(held / "profile" / "profile.csv").set_index("element")
    assert B.label.equals(C.label) and (B.mu - C.mu).abs().max() == 0
    assert json.loads((out / "summary.json").read_text())["label_changes_B_to_C"] == []
    # a run folder whose case details do not give the stored tables is refused
    (run / "local_001.csv").write_text((run / "local_002.csv").read_text())
    with pytest.raises(SystemExit, match="not the code/0 run"):
        hom.main([str(run), "--heldout", str(held), "--stored", str(run)])
