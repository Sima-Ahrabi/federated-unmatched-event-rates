"""Event logs: reading cases, event-order rules, virtual organizations and edits.

A case keeps all its events, including repeated activities. The event order is
always an explicit rule (``ORDERS``); it is recorded in every local manifest.
"""

from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
import csv
import gzip
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Case:
    uid: str
    original_id: str
    organization: str
    events: tuple[str, ...]
    # One (UTC instant in ns, date-only flag) per event, in the order of `events`; None when
    # the order rule reads no timestamps (order: input) or the events were edited without them.
    stamps: tuple | None = None


# Event-order rules: name -> (sort key, rule for equal keys, seeding).
#   sort key "timestamp" = full timestamp; "date" = calendar date in the recorded offset.
ORDERS = {
    "input": ("none", "file", None),  # no sorting (file order)
    "source": ("timestamp", "file", None),  # stable sort: equal timestamps keep file order
    "code": ("timestamp", "label", None),  # equal timestamps by activity code
    "day-code": ("date", "label", None),  # date only; equal dates by activity code
    "day-random": ("date", "random", "sha256(case id)"),  # date only; equal dates in random order
}


def order_rule(options):
    """Normalized order rule (recorded in the local manifest and compared by the aggregator)."""
    name = options.get("order", "input")
    if name not in ORDERS:
        raise ValueError(f"order must be one of {sorted(ORDERS)}")
    key, ties, seeding = ORDERS[name]
    seed = None
    if ties == "random":
        seed = options.get("order_seed", options.get("tie_seed"))
        if type(seed) is not int or seed < 0:
            raise ValueError(f"order {name} needs an explicit order_seed (nonnegative integer)")
    return {
        "name": name,
        "sort_key": key,
        "equal_keys": ties,
        "order_seed": seed,
        "seeding": seeding,
        "calendar_date": "date in the recorded time-zone offset" if key == "date" else None,
    }


def _time_fields(value, cid):
    """(UTC instant in ns, calendar date in the RECORDED offset, date-only flag) of one timestamp.

    Date and time of day are read in the timestamp's own offset: converting to UTC first
    would move '00:00 at +02:00' to 22:00 of the previous day. Each value is parsed on
    its own, so mixed fractional-second precision and mixed offsets (daylight saving
    time) inside one case are accepted.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"Missing timestamp in {cid}; choose input order if justified")
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Unreadable timestamp {value!r} in case {cid}") from exc
    if pd.isna(ts):
        raise ValueError(f"Missing timestamp in {cid}; choose input order if justified")
    instant = ts.tz_convert("UTC") if ts.tzinfo is not None else ts.tz_localize("UTC")
    date_only = (ts.hour, ts.minute, ts.second, ts.microsecond, ts.nanosecond) == (0, 0, 0, 0, 0)
    return int(instant.value), ts.date().toordinal(), bool(date_only)


def _random_keys(rule, cid, source_index, n):
    # The order of a case depends only on (order seed, case ID), not on the
    # organization, the source file or the processing order (case-local order).
    digest = hashlib.sha256(str(cid).encode("utf-8")).digest()
    rnd = np.random.default_rng([rule["order_seed"], int.from_bytes(digest, "big")])
    return rnd.random(n)


def tie_counts(stamps):
    """Order statistics of one case: events, consecutive pairs, tied pairs (pairs of
    neighbours with equal full timestamps after a timestamp sort), date-only events."""
    n = len(stamps)
    tied = n - len({s[0] for s in stamps})
    return {
        "cases": 1,
        "events": n,
        "pairs": max(0, n - 1),
        "tied_pairs": tied,
        "cases_with_tie": int(tied > 0),
        "date_only_events": sum(1 for s in stamps if s[1]),
    }


def _value(element, key):
    for child in element:
        if child.get("key") == key:
            return child.get("value")
    return None


def read_source(path: Path, spec: dict, options: dict, source_index: int):
    """Read one XES or CSV source. Returns the cases and a table of input counts.

    CSV case IDs must be unique within an organization; XES trace IDs unique per source.
    """
    activity_key = options.get("activity", "concept:name")
    case_key = options.get("case_id", "case:concept:name")
    org_key = options.get("organization")
    time_key = options.get("timestamp", "time:timestamp")
    lifecycle_key = options.get("lifecycle", "lifecycle:transition")
    rule = order_rule(options)  # validates the order name and its seed (see ORDERS)
    order = rule["name"]
    fixed_org = spec.get("organization")
    raw = []
    if path.name.lower().endswith((".xes", ".xes.gz")):
        opener = gzip.open if path.name.lower().endswith(".gz") else open
        with opener(path, "rb") as handle:
            context = ET.iterparse(handle, events=("start", "end"))
            _, root = next(context)
            for event, node in context:
                if event != "end" or node.tag.split("}")[-1] != "trace":
                    continue
                cid = _value(node, options.get("xes_case_id", "concept:name"))
                if cid is None or not str(cid).strip():
                    raise ValueError(f"Missing XES trace identifier in {path}")
                trace_org = _value(node, org_key) if org_key else None
                rows, observed_orgs = [], set()
                for child in node:
                    if child.tag.split("}")[-1] != "event":
                        continue
                    rows.append(
                        (_value(child, activity_key), _value(child, time_key), _value(child, lifecycle_key))
                    )
                    ov = _value(child, org_key) if org_key else None
                    if ov is not None:
                        observed_orgs.add(str(ov))
                if trace_org is not None:
                    observed_orgs.add(str(trace_org))
                if fixed_org is None and org_key and len(observed_orgs) != 1:
                    raise ValueError(
                        f"Case {cid}: missing or conflicting organization values; resolve explicitly."
                    )
                org = str(
                    fixed_org
                    if fixed_org is not None
                    else next(iter(observed_orgs)) if observed_orgs else "pooled"
                )
                raw.append((str(cid), org, rows))
                node.clear()
                root.clear()
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=options.get("delimiter", ","))
            required = {case_key, activity_key}
            if org_key and fixed_org is None:
                required.add(org_key)
            if order != "input":
                required.add(time_key)
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"{path}: missing columns {required - set(reader.fieldnames or [])}")
            groups = defaultdict(list)
            for row in reader:
                cid = row[case_key]
                org = str(fixed_org if fixed_org is not None else row.get(org_key, "pooled"))
                if not cid or not org:
                    raise ValueError("Empty case ID or organization in CSV")
                groups[(cid, org)].append((row[activity_key], row.get(time_key), row.get(lifecycle_key)))
            raw = [(cid, org, rows) for (cid, org), rows in groups.items()]
    else:
        raise ValueError(f"Supported inputs: .csv, .xes, .xes.gz; received {path}")

    result, audit, seen = [], Counter(), set()
    for cid, org, rows in raw:
        uid = json.dumps([source_index, org, cid], ensure_ascii=False, separators=(",", ":"))
        if uid in seen:
            raise ValueError(f"Duplicate trace ID within source/organization: {cid}")
        seen.add(uid)
        audit["raw_cases"] += 1
        audit["raw_events"] += len(rows)
        processed = []
        for act, stamp, life in rows:
            audit["raw_lifecycle__" + str(life if life is not None else "MISSING")] += 1
            if act is None or not str(act).strip():
                raise ValueError(f"Missing activity in case {cid}")
            act = str(act)  # no trimming, lowercasing or label merging
            if options.get("keep_lifecycle") is not None:
                if life is None:
                    raise ValueError("Lifecycle filter requested but an event has no lifecycle")
                if str(life) != str(options["keep_lifecycle"]):
                    audit["events_removed_lifecycle"] += 1
                    continue
            if options.get("include_regex") is not None and not re.fullmatch(options["include_regex"], act):
                audit["events_removed_include_regex"] += 1
                continue
            processed.append((act, stamp))
        stamps = None
        if order != "input":
            fields = [_time_fields(v[1], cid) for v in processed]
            instants = [f[0] for f in fields]
            # Is the source file chronological inside this case?  If yes, a stable
            # timestamp sort changes only the order of equal timestamps.
            audit["source_decreasing_time_pairs"] += sum(b < a for a, b in zip(instants, instants[1:]))
            key, ties = rule["sort_key"], rule["equal_keys"]
            primary = instants if key == "timestamp" else [f[1] for f in fields]
            if ties == "label":
                indices = sorted(range(len(processed)), key=lambda j: (primary[j], processed[j][0]))
            elif ties == "random":
                keys = _random_keys(rule, cid, source_index, len(processed))
                indices = sorted(range(len(processed)), key=lambda j: (primary[j], keys[j]))
            else:
                indices = sorted(range(len(processed)), key=lambda j: primary[j])  # stable: file order
            audit["cases_reordered"] += int(indices != list(range(len(indices))))
            processed = [processed[j] for j in indices]
            stamps = tuple((fields[j][0], fields[j][2]) for j in indices)
            counts = tie_counts(stamps)
            audit["timestamp_ties"] += counts["tied_pairs"]
            audit["consecutive_pairs"] += counts["pairs"]
            audit["cases_with_tie"] += counts["cases_with_tie"]
            audit["date_only_events"] += counts["date_only_events"]
        events = tuple(v[0] for v in processed)
        if any(label == ">>" for label in events):
            raise ValueError("Activity '>>' is reserved by the alignment implementation")
        result.append(Case(uid, cid, org, events, stamps))  # empty cases are retained
        audit["retained_events"] += len(events)
        audit["empty_cases"] += int(not events)
    if not result:
        raise ValueError(f"No cases in {path}")
    return result, dict(audit)


def project_case(case, alphabet):
    """Keep only events whose label is in `alphabet` (their timestamps are kept with them)."""
    keep = [j for j, a in enumerate(case.events) if a in alphabet]
    stamps = None if case.stamps is None else tuple(case.stamps[j] for j in keep)
    return replace(case, events=tuple(case.events[j] for j in keep), stamps=stamps)


def partition(cases, k, scheme, seed, largest_share=0.60):
    """Assign cases at random to k virtual organizations O01..Ok.

    balanced: equal sizes up to rounding; imbalanced: O01 receives `largest_share` of the
    cases and the others share the rest equally. `seed` is an int or a NumPy SeedSequence.
    """
    if k < 2 or len(cases) < k:
        raise ValueError("Virtual federation requires 2 <= k <= number of evaluation cases")
    if scheme == "balanced":
        weights = np.ones(k) / k
    elif scheme == "imbalanced":
        if not 1 / k <= largest_share < 1:
            raise ValueError("largest_share must be in [1/k, 1)")
        weights = np.array([largest_share] + [(1 - largest_share) / (k - 1)] * (k - 1))
    else:
        raise ValueError(f"Unknown partition scheme: {scheme}")
    ideal = weights * len(cases)
    sizes = np.floor(ideal).astype(int)
    for j in np.argsort(-(ideal - sizes), kind="stable")[: len(cases) - int(sizes.sum())]:
        sizes[j] += 1
    if np.any(sizes == 0):
        raise ValueError("An organization would be empty. Use more cases or less imbalance.")
    ordered = sorted(cases, key=lambda c: c.uid)
    permutation = np.random.default_rng(seed).permutation(len(ordered))
    output, start = {}, 0
    for j, size in enumerate(sizes):
        name = f"O{j+1:02d}"
        output[name] = [
            replace(ordered[int(i)], organization=name) for i in permutation[start : start + size]
        ]
        start += size
    return output


def _edit_positions(events, target, operator):
    """Positions (into `events`) of the edited sequence, or None if the edit changes nothing."""
    if target not in events:
        return None
    positions = list(range(len(events)))
    i = list(events).index(target)
    if operator == "delete_first":
        positions.pop(i)
    elif operator == "duplicate_first":
        positions.insert(i + 1, i)
    elif operator == "move_first_to_end":
        positions.append(positions.pop(i))
    else:
        raise ValueError(f"Unknown injection operator: {operator}")
    return positions


def mutate(events, target, operator):
    """Return one sequence edit. A changed sequence is not necessarily nonconforming."""
    positions = _edit_positions(events, target, operator)
    return events if positions is None else tuple(events[j] for j in positions)


def edit_case(case, target, operator):
    """The same edit as `mutate`, applied to a Case; event timestamps move with their events."""
    positions = _edit_positions(case.events, target, operator)
    if positions is None:
        return case
    stamps = None if case.stamps is None else tuple(case.stamps[j] for j in positions)
    return replace(case, events=tuple(case.events[j] for j in positions), stamps=stamps)


# ---------------------------------------------------------------------------
# Controlled experiments: injection of edits, at most one edit per case
# ---------------------------------------------------------------------------
# The indicator that each edit is expected to produce on the edited activity
# (certification checks whether the selected alignments show it):
#   move_first_to_end -> an unmatched event (log move);  delete_first -> a model move;
#   duplicate_first -> an unmatched event.
OPERATOR_INDICATOR = {
    "move_first_to_end": "violation",
    "delete_first": "omission",
    "duplicate_first": "unmatched",
}


def resolve_scope(scope, groups, rng=None):
    """The organizations in which an edit is injected."""
    names = sorted(groups)
    if scope == "all":
        return names
    if scope in ("first_half", "second_half"):
        m = int(np.ceil(len(names) / 2))
        return names[:m] if scope == "first_half" else names[m:]
    if isinstance(scope, dict) and set(scope) == {"last"}:
        m = int(scope["last"])
        if not 1 <= m <= len(names):
            raise ValueError(f"scope last={m} needs 1..{len(names)} organizations")
        return names[-m:]
    raise ValueError(f"Unknown injection scope: {scope!r}")


class InfeasibleInjection(ValueError):
    """The designed rate needs more eligible, unedited cases than exist."""


def inject_design(groups, scenario, seed, fits=None, stream_seed=None):
    """Inject several targets at designed rates; each case receives at most one change.

    Rate base.  With ``rate_base: exposed`` (default) the designed rate q is a share of
    the EXPOSED cases of the organization, m_i(t) = cases that contain the target; with
    ``rate_base: all_cases`` it is a share of all n_i cases.  Base b_i = m_i(t) or n_i.

    exact     : exactly round(q * b_i) cases are modified, sampled without replacement;
    bernoulli : every eligible, still unmodified case is modified with probability
                p = q * b_i / u_i (u_i = eligible unmodified cases), so the EXPECTED share
                of the base is q; p > 1 is infeasible and raises InfeasibleInjection.
    Eligible cases are (a) still unmodified, (b) changed by the operator, and (c) if a
    fitting oracle ``fits`` is supplied, turned from fitting into non-fitting by the
    operator (``fits(events) -> bool`` uses only the optimal alignment cost, which is
    the same for every optimal alignment).  The realized counts are the ground truth.
    """
    injections = scenario["injections"]
    rate_base = scenario.get("rate_base", "exposed")
    if rate_base not in {"exposed", "all_cases"}:
        raise ValueError("rate_base must be exposed or all_cases")
    names = sorted(groups)
    output = {org: list(sorted(groups[org], key=lambda c: c.uid)) for org in names}
    chosen = {}  # case uid -> (injection index, changed events)
    summary = []
    for j, inj in enumerate(injections):
        target, operator = inj["target"], inj["operator"]
        if operator not in OPERATOR_INDICATOR:
            raise ValueError(f"Unknown injection operator: {operator}")
        rate_by_org = inj.get("rate_by_organization")
        if rate_by_org is not None and set(rate_by_org) != set(names):
            raise ValueError("rate_by_organization must specify every organization")
        rate = float(inj.get("rate", 0))
        if not 0 <= rate < 1:
            raise ValueError("Injection rate must be in [0,1)")
        rng = np.random.default_rng(
            [int(seed), j, 7919]
            if stream_seed is None
            else np.random.SeedSequence(stream_seed.entropy, spawn_key=tuple(stream_seed.spawn_key) + (j,))
        )
        selected = resolve_scope(inj.get("scope", "all"), groups)
        candidates = {}
        also = inj.get("require_also")  # paired designs: the case must allow the swap too
        for org in selected:
            for case in output[org]:
                if case.uid in chosen:
                    continue
                changed = mutate(case.events, target, operator)
                if changed != case.events:
                    if also is not None:
                        alt = mutate(case.events, also, operator)
                        if alt == case.events:
                            continue
                        candidates.setdefault(org, []).append((case, changed, alt))
                    else:
                        candidates.setdefault(org, []).append((case, changed, None))
        if fits is not None:
            fits.prime(
                [x for lst in candidates.values() for _, ch, alt in lst for x in (ch, alt) if x is not None]
            )
        for org in names:
            local_rate = float(rate_by_org[org]) if rate_by_org is not None else rate
            if not 0 <= local_rate < 1:
                raise ValueError("Each organization rate must be in [0,1)")
            n = len(output[org])
            exposure = sum(target in c.events for c in output[org])  # m_i(t), original cases
            base = exposure if rate_base == "exposed" else n
            need = local_rate * base if org in selected else 0.0
            want = int(round(need))
            pool = candidates.get(org, [])
            expect = inj.get("expect", "deviation")
            if expect not in {"deviation", "allowed"}:
                raise ValueError("expect must be deviation or allowed")
            if fits is not None:
                # deviation: the change must leave the model language (non-fitting);
                # allowed  : control condition, the change must stay inside it.
                # require_also: the swapped change must also be a deviation with the SAME
                # number of visible deviations, so per-case fitness is identical in the pair.
                pool = [
                    (c, ch, alt)
                    for c, ch, alt in pool
                    if fits(ch) == (expect == "allowed")
                    and (alt is None or (not fits(alt) and fits.cost(alt) == fits.cost(ch)))
                ]
            pool = [(c, ch) for c, ch, _ in pool]
            sampling = scenario.get("sampling", "exact")
            if org in selected and local_rate > 0 and base == 0:
                raise InfeasibleInjection(
                    f"Injection {j} ({target}, {operator}): no case of {org} " f"contains {target}."
                )
            if want > len(pool) or (sampling == "bernoulli" and need > len(pool)):
                raise InfeasibleInjection(
                    f"Injection {j} ({target}, {operator}) needs {need:.1f} eligible cases in {org} "
                    f"but only {len(pool)} exist."
                )
            if sampling == "exact":
                picks = rng.choice(len(pool), size=want, replace=False) if want else []
            elif sampling == "bernoulli":
                # Each eligible case is changed independently with probability q, so the
                # EXPECTED share of the base is `rate` and realized rates show binomial
                # sampling noise.  The realized counts are the ground truth.
                q = (need / len(pool)) if (org in selected and pool) else 0.0
                draws = rng.random(len(pool))
                picks = [i for i in range(len(pool)) if draws[i] < q]
                want = len(picks)
            else:
                raise ValueError("sampling must be exact or bernoulli")
            for p in sorted(int(x) for x in picks):
                case, changed = pool[p]
                chosen[case.uid] = (j, changed)
            summary.append(
                {
                    "injection": j,
                    "target": target,
                    "operator": operator,
                    "designed_indicator": OPERATOR_INDICATOR[operator],
                    "expect": expect,
                    "regime": inj.get("regime"),
                    "organization": org,
                    "selected": org in selected,
                    "cases": n,
                    "exposure": exposure,
                    "rate_base": rate_base,
                    "eligible_cases": len(pool),
                    "modified_cases": want,
                    "requested_rate": local_rate if org in selected else 0.0,
                    "designed_rate": want / n,  # share of all cases
                    "designed_rate_exposed": want / exposure if exposure else float("nan"),
                }
            )
    manifest = []
    for org in names:
        new_cases = []
        for case in output[org]:
            j, changed = chosen.get(case.uid, (None, None))
            if j is None:
                new_cases.append(case)
            else:
                edited = edit_case(case, injections[j]["target"], injections[j]["operator"])
                if edited.events != changed:
                    raise AssertionError("edit_case and mutate disagree")
                new_cases.append(edited)
            inj = injections[j] if j is not None else {}
            manifest.append(
                {
                    "case_uid": case.uid,
                    "original_case_id": case.original_id,
                    "organization": org,
                    "seed": seed,
                    "modified": j is not None,
                    "injection": j,
                    "target": inj.get("target"),
                    "operator": inj.get("operator"),
                    "designed_indicator": OPERATOR_INDICATOR.get(inj.get("operator")),
                    "expect": inj.get("expect", "deviation") if j is not None else None,
                    "regime": inj.get("regime"),
                    "before_length": len(case.events),
                    "after_length": len(changed) if j is not None else len(case.events),
                }
            )
        output[org] = new_cases
    return output, pd.DataFrame(manifest), pd.DataFrame(summary)


def inject_paired(groups, base_manifest, scenario, fits=None):
    """Same cases as a previous design, different activity (equal-fitness pairs).

    `scenario["injections"]` has two entries with the same operator: [0] is the target
    of the base design (kept in the organizations of its scope), [1] the swapped
    target (used in the organizations of its scope).  Every case that was changed
    in the base design is changed again, in the same way, but on injection [1]'s
    target where its scope applies.  The number of changed cases per organization,
    the cases themselves and the number of visible deviations per case are therefore
    identical to the base design; only the deviating activity differs.
    """
    keep, swap = scenario["injections"]
    if keep["operator"] != swap["operator"]:
        raise ValueError("Paired designs must use the same operator")
    swap_orgs = set(resolve_scope(swap.get("scope", "all"), groups))
    keep_orgs = set(resolve_scope(keep.get("scope", "all"), groups))
    if swap_orgs & keep_orgs or (swap_orgs | keep_orgs) != set(groups):
        raise ValueError("Paired design scopes must split the organizations into two parts")
    modified = base_manifest[base_manifest.modified].set_index("case_uid")
    if (modified.target != keep["target"]).any():
        raise ValueError("The base design must change only the kept target")
    names = sorted(groups)
    output, manifest, summary = {}, [], []
    candidates = []
    for org in names:
        for case in groups[org]:
            if case.uid in modified.index and org in swap_orgs:
                candidates.append(mutate(case.events, swap["target"], swap["operator"]))
    if fits is not None:
        fits.prime(candidates)
    for org in names:
        new_cases, counts = [], [0, 0]
        for case in sorted(groups[org], key=lambda c: c.uid):
            j = None
            if case.uid in modified.index:
                j = 1 if org in swap_orgs else 0
                inj = swap if j else keep
                changed = mutate(case.events, inj["target"], inj["operator"])
                if changed == case.events or (fits is not None and fits(changed)):
                    raise ValueError(
                        f"Case {case.uid}: the swapped change is not a deviation; choose co-occurring certified targets"
                    )
                if (
                    fits is not None
                    and j == 1
                    and fits.cost(changed) != fits.cost(mutate(case.events, keep["target"], keep["operator"]))
                ):
                    raise ValueError(
                        f"Case {case.uid}: swapped change has a different deviation cost; use require_also in the base design"
                    )
                counts[j] += 1
                new_cases.append(edit_case(case, inj["target"], inj["operator"]))
            else:
                new_cases.append(case)
            inj = (swap if j else keep) if j is not None else {}
            manifest.append(
                {
                    "case_uid": case.uid,
                    "original_case_id": case.original_id,
                    "organization": org,
                    "seed": int(base_manifest.seed.iloc[0]),
                    "modified": j is not None,
                    "injection": j,
                    "target": inj.get("target"),
                    "operator": inj.get("operator"),
                    "designed_indicator": OPERATOR_INDICATOR.get(inj.get("operator")),
                    "expect": "deviation" if j is not None else None,
                    "regime": inj.get("regime"),
                    "before_length": len(case.events),
                    "after_length": len(new_cases[-1].events),
                }
            )
        output[org] = new_cases
        n = len(new_cases)
        for j, inj in enumerate((keep, swap)):
            summary.append(
                {
                    "injection": j,
                    "target": inj["target"],
                    "operator": inj["operator"],
                    "designed_indicator": OPERATOR_INDICATOR[inj["operator"]],
                    "expect": "deviation",
                    "regime": inj.get("regime"),
                    "organization": org,
                    "selected": org in (swap_orgs if j else keep_orgs),
                    "cases": n,
                    "eligible_cases": None,
                    "modified_cases": counts[j],
                    "designed_rate": counts[j] / n,
                }
            )
    return output, pd.DataFrame(manifest), pd.DataFrame(summary)
