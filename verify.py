"""Check the numeric tensor, offline heatmap and main aggregate results using only Python."""
import csv
import hashlib
import json
import re
from collections import Counter
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "validation" / "results"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def tensor_and_heatmap():
    raw = (ROOT / "tensor_records.json").read_bytes()
    checksum = (ROOT / "tensor_records.sha256").read_text(encoding="ascii").split()
    require(checksum == [hashlib.sha256(raw).hexdigest(), "tensor_records.json"], "Checksum mismatch")
    tensor = json.loads(raw)
    datasets, sensors, methods = (tensor["axes"][key] for key in ("datasets", "sensors", "methods"))
    require((len(datasets), len(sensors), len(methods)) == (21, 114, 6), "Unexpected axis sizes")
    data_ids = {row["i"]: row["id"] for row in datasets}
    channels = {row["j"]: (row["idea_id"], row["representation"]) for row in sensors}
    estimator = {row["k"]: row["id"] for row in methods}
    counts, cells, pairs, lookup = Counter(), set(), set(), {}
    for values in tensor["records"]:
        row = dict(zip(tensor["fields"], values, strict=True))
        i, j, k = (row[axis] for axis in ("i", "j", "k"))
        cells.add((i, j, k))
        pairs.add((i, j))
        counts[row["status"]] += 1
        if row["status"] == "zero":
            require(row["eligible"] == 0 and row["evaluations"] > 0, "Invalid zero")
        elif row["status"] == "positive":
            require(0 < row["eligible"] <= row["evaluations"], "Invalid positive count")
        else:
            require(row["eligible_source_fraction_mean"] is None, "Unknown fraction has a value")
        key = (data_ids[i], *channels[j], row["analysis_cohort"], row["duration"], row["variant"],
               row["snr_db"], estimator[k], row["scale"])
        require(key not in lookup, "Duplicate condition")
        lookup[key] = [row[field] for field in (
            "eligible_source_fraction_mean", "evaluations", "observed_evaluations", "finite",
            "supported", "technical", "eligible", "unknown_gate_evaluations", "sources",
            "eligible_fraction_sources", "eligible_ci_low", "eligible_ci_high", "mean_source_finite",
            "mean_source_supported", "mean_source_eligible", "sources_with_eligible_value")]
    require(counts == {"positive": 2717, "zero": 7882, "unknown": 124}, "Unexpected status counts")
    require((len(cells), len(pairs)) == (816, 144), "Unexpected coordinate counts")
    require({i for i, _ in pairs} == set(range(1, 21)), "Unexpected time-series datasets")
    require(sum(bool(row["descriptive"]) for row in datasets) == 1 and datasets[-1]["descriptive"],
            "Missing descriptive dataset")
    html = (ROOT / "tensor_heatmap_en.html").read_text(encoding="utf-8")
    embedded = re.search(r'<script type="application/json" id="tensorData">(.*?)</script>', html, re.S)
    require(embedded is not None, "Missing heatmap data")
    view = json.loads(embedded.group(1))
    require(len(view["groups"]) == 944, "Unexpected number of condition groups")
    for ds, channel, series, cohort, duration, variant, snr, entries in view["groups"]:
        for (method, scale), entry in zip(view["columns"], entries, strict=True):
            if entry is None:
                continue
            key = (ds, channel, series, cohort, float(duration) if duration else None,
                   variant, float(snr) if snr else None, method, scale)
            require(lookup.pop(key, None) == entry, f"Heatmap mismatch for {key}")
    require(not lookup, "Some tensor records are absent from the heatmap")
    print("Tensor and heatmap agree on 10,723 records across 816 occupied cells.")


def comparisons():
    matched = read_csv("matched_channels.csv")
    pairs = {(r["i"], r["wave_j"], r["interval_j"]) for r in matched}
    require(len(matched) == 450 and len(pairs) == 25 and len({r["i"] for r in matched}) == 9,
            "Unexpected number of comparisons")
    summary = read_csv("matched_summary.csv")
    require(len(summary) == 18, "Expected six estimators and three durations")
    for row in summary:
        selected = [r for r in matched if r["method"] == row["method"] and r["duration"] == row["duration"]]
        require(len(selected) == 25, "Missing pair")
        ids = {r["i"] for r in selected}
        for field, target in (("waveform", "wave_percent"), ("intervals", "interval_percent")):
            means = []
            for i in ids:
                values = [float(r[field]) for r in selected if r["i"] == i]
                means.append(sum(values) / len(values))
            require(isclose(100 * sum(means) / len(means), float(row[target]), abs_tol=1e-10), target)
        require(isclose(float(row["wave_percent"]) - float(row["interval_percent"]),
                        float(row["difference_pp"]), abs_tol=1e-10), "Eligibility difference")
    print("Verified 450 comparisons and all 18 dataset-weighted summaries.")
    main = [row for row in read_csv("external_groups.csv") if row["scenario"] == "main"]
    keys = ("people", "contributors", "minutes", "pairs", "near", "discrepant")
    expected = {"WRIST": (8, 7, 101, 92, 88, 58), "IEEE": (12, 10, 54, 35, 15, 6),
                "CapnoBase": (42, 42, 336, 313, 173, 3), "MIMIC": (100, 92, 1000, 671, 381, 26)}
    observed = {r["dataset"]: tuple(int(r[k]) for k in keys) for r in main}
    require(len(main) == 4 and observed == expected, "Evaluation counts")
    print("Four evaluation datasets verified. Paired estimates cover 151 of 162 participants.")


if __name__ == "__main__":
    tensor_and_heatmap()
    comparisons()
