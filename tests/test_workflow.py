"""The federated workflow: local_step.py (prepare, local, finalize), manifests and aggregator."""

import json
import sys

import pandas as pd
import pytest
import yaml
from pm4py.objects.petri_net.importer import importer as pnml_in

import aggregator
import local_step
from fedexp import protocol, stack
from fedexp.data import read_source
from fedexp.diagnosis import signatures
from fedexp.stack import file_sha256
from fedexp.workflow import config, local_manifest, expected_manifest_fields, federation_fitness
from models import choice_model, make_config, cases


def run_all(path, order=("B", "A")):
    run = local_step.prepare(path)
    for org in order:  # any order, as separate organizations would
        local_step.local(run, org)
    local_step.finalize(run)
    return run


def test_local_step_equals_a_direct_computation(tmp_path):
    path = make_config(tmp_path)
    run = run_all(path)
    cfg = config(path)
    net, im, fm = pnml_in.apply(str(run / "reference_model.pnml"))
    tables = {}
    for j, (org, file) in enumerate((("A", "a.csv"), ("B", "b.csv")), start=1):
        cs, _ = read_source(tmp_path / file, {"organization": org}, cfg["input"], j - 1)
        direct, *_ = signatures(cs, net, im, fm, cfg["alignment"])
        direct.to_csv(tmp_path / f"direct_{j}.csv", index=False)
        assert (tmp_path / f"direct_{j}.csv").read_bytes() == (run / f"local_{j:03d}.csv").read_bytes()
        tables[org] = pd.read_csv(run / f"local_{j:03d}.csv")
    profile = pd.read_csv(run / "profile" / "profile.csv", keep_default_na=False)
    assert profile.label.tolist() == protocol.federated_profile(tables).label.tolist()
    status = json.loads((run / "status.json").read_text())
    assert status["status"] == "completed" and status["manifest_check"] == "passed" and status["complete"]
    summary = json.loads((run / "federation_summary.json").read_text())
    assert summary["cases"] == 40 and 0 < summary["log_fitness"] < 1
    for name in (
        "local_rates.csv",
        "threshold_grid.csv",
        "threshold_grid_summary.csv",
        "denominator_variant.csv",
    ):
        assert (run / "profile" / name).is_file()


def _federation(tmp_path):
    """Two organizations with tables and manifests written as local_step.py does."""
    net, im, fm = choice_model()
    cfg = {
        "input": {"activity": "concept:name", "order": "source"},
        "alignment": {"policy": "canonical", "tie_salt": 0},
    }
    groups = {
        "a": cases(("inc", "S", "end"), ("S", "inc", "end"), ("inc", "B", "end"), org="a"),
        "b": cases(("inc", "B", "end"), ("inc", "end", "S"), ("inc", "S", "end"), org="b"),
    }
    meta = []
    for j, (org, cs) in enumerate(sorted(groups.items())):
        t, *_ = signatures(cs, net, im, fm, cfg["alignment"])
        f = tmp_path / f"local_{j + 1:03d}.csv"
        t.to_csv(f, index=False)
        (tmp_path / f"local_{j + 1:03d}.manifest.json").write_text(
            json.dumps(local_manifest(org, cs, net, im, fm, cfg, table_file=f))
        )
        meta.append({"organization": org, "local_file": f.name})
    (tmp_path / "local_metadata.json").write_text(json.dumps(meta))
    return tmp_path, expected_manifest_fields(cfg, net, im, fm)


def _edit(m, path, value):
    node = m
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value


CHANGES = [
    (("algorithm", "pm4py"), "2.8.0"),  # another PM4Py version
    (("lp_solver", "name"), "scipy"),  # another LP solver
    (("lp_solver", "version"), "1.3.2"),  # another solver version
    (("alphabet", "sha256"), "0" * 64),  # another alphabet
    (("order_rule", "name"), "code"),  # another order rule
    (("alignment_policy", "tie_salt"), 1),  # another selection seed
    (("fedexp_version",), "0.9.0"),  # another code version
    (("selection_canary_sha256",), "d" * 64),  # an environment that selects differently
    (("model_fingerprint",), "c" * 64),  # another model
    (("m_min",), 20),
]


@pytest.mark.parametrize("path,value", CHANGES)
def test_aggregator_rejects_a_table_from_another_environment_or_rule(tmp_path, path, value):
    folder, expected = _federation(tmp_path)
    assert aggregator.run(folder, expected=expected)["local_tables"]["manifest_check"] == "passed"
    m = json.loads((folder / "local_002.manifest.json").read_text())
    _edit(m, path, value)
    (folder / "local_002.manifest.json").write_text(json.dumps(m))
    with pytest.raises(aggregator.ManifestError):
        aggregator.run(folder)


@pytest.mark.parametrize("path,value", CHANGES)
def test_manifests_are_checked_against_the_shared_configuration(tmp_path, path, value):
    """The same change in every manifest passes the mutual check but not the configuration check."""
    folder, expected = _federation(tmp_path)
    for j in (1, 2):
        m = json.loads((folder / f"local_{j:03d}.manifest.json").read_text())
        _edit(m, path, value)
        (folder / f"local_{j:03d}.manifest.json").write_text(json.dumps(m))
    aggregator.run(folder)
    with pytest.raises(aggregator.ManifestError, match="shared configuration"):
        aggregator.run(folder, expected=expected)


def test_aggregator_reads_a_folder_with_only_tables_and_manifests(tmp_path):
    """Without local_metadata.json the organization names come from the manifests."""
    folder, expected = _federation(tmp_path)
    with_metadata = aggregator.run(folder, expected=expected, out=tmp_path / "p1")
    (folder / "local_metadata.json").unlink()
    without = aggregator.run(folder, expected=expected, out=tmp_path / "p2")
    assert without["organizations"] == with_metadata["organizations"] == ["a", "b"]
    assert without["profile"]["labels"] == with_metadata["profile"]["labels"]
    (folder / "local_002.manifest.json").unlink()
    with pytest.raises(aggregator.ManifestError, match="without manifest"):
        aggregator.run(folder)


def test_aggregator_rejects_a_table_edited_after_its_manifest(tmp_path):
    folder, _ = _federation(tmp_path)
    t = pd.read_csv(folder / "local_001.csv")
    t.loc[0, "log_move_cases"] += 1
    t.to_csv(folder / "local_001.csv", index=False)
    with pytest.raises(aggregator.ManifestError, match="changed after its manifest"):
        aggregator.run(folder)


@pytest.mark.parametrize(
    "column,value",
    [
        ("log_move_cases", 99),
        ("violation_count", 3),
        ("executed_cases", -1),
        ("omission_count", 99),
        ("required_cases", 1.5),
    ],
)
def test_aggregator_rejects_invalid_counts(tmp_path, column, value):
    folder, _ = _federation(tmp_path)
    t = pd.read_csv(folder / "local_001.csv").astype({column: object})
    t.loc[0, column] = value
    t.to_csv(folder / "local_001.csv", index=False)
    with pytest.raises(aggregator.ManifestError, match="invalid counts|nonnegative integers"):
        aggregator.check_table("a", pd.read_csv(folder / "local_001.csv"))


def test_finalize_rejects_missing_manifests(tmp_path):
    run = local_step.prepare(make_config(tmp_path))
    for org in ("A", "B"):
        local_step.local(run, org)
    for p in run.glob("local_*.manifest.json"):
        p.unlink()
    with pytest.raises(aggregator.ManifestError):
        local_step.finalize(run)
    assert json.loads((run / "status.json").read_text())["status"] != "completed"


def test_finalize_rejects_a_missing_organization(tmp_path):
    run = local_step.prepare(make_config(tmp_path))
    local_step.local(run, "A")
    with pytest.raises(SystemExit, match="missing"):
        local_step.finalize(run)


def test_two_runs_of_one_organization_are_identical(tmp_path):
    path = make_config(tmp_path)
    cfg = yaml.safe_load(path.read_text())
    cfg["precision_local"] = True
    path.write_text(yaml.safe_dump(cfg))
    metas = []
    for _ in range(2):
        run = local_step.prepare(path)
        local_step.local(run, "B")
        metas.append(json.loads((run / "local_002.meta.json").read_text()))
    assert metas[0]["case_level_sha256"] == metas[1]["case_level_sha256"]
    assert metas[0]["etc_precision"] == metas[1]["etc_precision"]


def test_local_step_stops_when_cvxopt_is_missing(tmp_path, monkeypatch):
    run = local_step.prepare(make_config(tmp_path))
    monkeypatch.setitem(sys.modules, "cvxopt", None)  # 'import cvxopt' now fails
    with pytest.raises(RuntimeError, match="cvxopt"):
        local_step.local(run, "A")


def test_local_step_stops_when_a_version_differs(tmp_path, monkeypatch):
    run = local_step.prepare(make_config(tmp_path))
    monkeypatch.setitem(stack.REQUIRED_VERSIONS, "cvxopt", "9.9.9")
    with pytest.raises(RuntimeError, match="Software environment differs"):
        local_step.local(run, "A")
    assert not list(run.glob("local_*.csv"))


def test_local_step_stops_when_a_log_differs_from_its_expected_hash(tmp_path):
    path = make_config(tmp_path)
    cfg = yaml.safe_load(path.read_text())
    cfg["sources"][0]["sha256"] = file_sha256(tmp_path / "a.csv")
    cfg["sources"][1]["sha256"] = "0" * 64
    path.write_text(yaml.safe_dump(cfg))
    run = local_step.prepare(path)
    local_step.local(run, "A")
    with pytest.raises(SystemExit, match="SHA-256"):
        local_step.local(run, "B")


def test_prepare_never_opens_a_log_file(tmp_path, monkeypatch):
    import fedexp.data

    path = make_config(tmp_path)
    (tmp_path / "a.csv").unlink()
    (tmp_path / "b.csv").unlink()  # the coordinator has no logs

    def forbidden(*args, **kwargs):
        raise AssertionError("prepare opened a log")

    monkeypatch.setattr(fedexp.data, "read_source", forbidden)
    monkeypatch.setattr(local_step, "read_source", forbidden)
    run = local_step.prepare(path)
    assert json.loads((run / "organizations.json").read_text()) == ["A", "B"]
    assert json.loads((run / "model_metadata.json").read_text())["logs_read_by_prepare"] == 0


def test_configuration_rejects_unknown_options(tmp_path):
    path = make_config(tmp_path)
    config(path)
    for key, value in (("max_cases", 10), ("alphabet", {"top_k": 3})):
        cfg = yaml.safe_load(path.read_text())
        cfg[key] = value
        bad = tmp_path / f"bad_{key}.yaml"
        bad.write_text(yaml.safe_dump(cfg))
        with pytest.raises(ValueError, match="Unknown"):
            config(bad)
    cfg = yaml.safe_load(path.read_text())
    cfg["alignment"]["timeout_per_trace"] = 0
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="time limits"):
        config(path)


def test_federation_fitness_comes_from_the_shared_sums():
    metas = [
        {"cases": 100, "sum_deviations": 10, "sum_bwc": 1000, "sum_trace_fitness": 99.0},
        {"cases": 100, "sum_deviations": 50, "sum_bwc": 200, "sum_trace_fitness": 75.0},
    ]
    f = federation_fitness(metas)
    assert f["log_fitness"] == pytest.approx(1 - 60 / 1200)  # not the mean of 0.99 and 0.75
    assert f["mean_trace_fitness"] == pytest.approx(0.87)


def test_robustness_rule_needs_completed_runs(tmp_path):
    from robustness_rule import load_condition

    (tmp_path / "profile").mkdir()
    (tmp_path / "profile" / "profile.csv").write_text("element,label,H\nA,systematic,\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="completed local_step run"):
        load_condition(tmp_path)
    (tmp_path / "status.json").write_text(json.dumps({"status": "running"}))
    with pytest.raises(SystemExit, match="not completed"):
        load_condition(tmp_path)
    (tmp_path / "status.json").write_text(json.dumps({"status": "completed", "complete": True}))
    profile, complete = load_condition(tmp_path)
    assert complete and profile.label.tolist() == ["systematic"]
