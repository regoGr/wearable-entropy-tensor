"""Independent, keyed audit of complete tensors. No source or estimator imports."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEY = ("i", "j", "k", "analysis_cohort", "duration", "variant", "scale", "snr_db")


def keyed(doc):
    if len(doc["fields"]) != len(set(doc["fields"])):
        raise ValueError("Repeated field")
    items = {}
    for row in doc["records"]:
        entry = dict(zip(doc["fields"], row, strict=True))
        key = tuple(entry[k] for k in KEY)
        if key in items:
            raise ValueError(f"Repeated record: {key}")
        items[key] = entry
    return items


def compare(expected, actual, atol=1e-8):
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("Choose a finite, nonnegative tolerance")
    meta = {k: expected[k] == actual[k] for k in ("axes", "fields", "counts")}
    ref, new = keyed(expected), keyed(actual)
    if not meta["fields"]:
        raise ValueError("Field definitions differ")
    by_dataset = defaultdict(Counter)
    field_errors, maxima = Counter(), defaultdict(float)
    evidence, details = [], []
    for key in sorted(set(ref) | set(new), key=str):
        count = by_dataset[key[0]]
        count["reference"] += int(key in ref)
        count["rebuilt"] += int(key in new)
        if key not in ref or key not in new:
            label = "missing" if key not in new else "extra"
            evidence.append([*key, label, 0, None, None])
            count[label] += 1
            continue
        a, b = ref[key], new[key]
        count["evaluations"] += b["evaluations"]
        count["observed_evaluations"] += b["observed_evaluations"]
        errors, largest, exact = [], 0., True
        for name in expected["fields"]:
            x, y = a[name], b[name]
            if x == y and (type(x) is type(y) or name in KEY):
                continue
            exact = False
            if (name not in KEY and type(x) is float and type(y) is float
                    and math.isfinite(x) and math.isfinite(y)):
                error = abs(x-y)
                largest = max(largest, error)
                maxima[name] = max(maxima[name], error)
                if error <= atol:
                    continue
            errors.append(name)
            field_errors[name] += 1
            details.append([*key, name, x, y])
        label = "different" if errors else "matching"
        count[label] += 1
        count["exact"] += int(exact)
        count["status_matches"] += int(a["status"] == b["status"])
        count["max_abs_error"] = max(count["max_abs_error"], largest)
        evidence.append([*key, label, len(a), largest, "|".join(errors)])
    columns = ("reference", "rebuilt", "matching", "exact", "different", "missing",
               "extra", "status_matches", "evaluations", "observed_evaluations")
    totals = {name: sum(row[name] for row in by_dataset.values()) for name in columns}
    blocks = []
    for i, row in sorted(by_dataset.items()):
        block = dict(i=i, dataset=expected["axes"]["datasets"][i-1]["id"])
        block.update({k: row[k] for k in (*columns, "max_abs_error")})
        blocks.append(block)
    passed = (all(meta.values()) and len(ref) == len(new) == totals["matching"] and
              bool(ref) and not actual.get("reconstruction", {}).get("partial", False))
    summary = dict(passed=passed, metadata_match=meta, absolute_tolerance=atol,
                   relative_tolerance=0, fields_per_record=len(expected["fields"]),
                   totals=totals, maximum_absolute_errors=dict(maxima),
                   different_fields=dict(field_errors), by_dataset=blocks)
    return summary, evidence, details


def save_table(path, names, rows):
    with path.open("x", encoding="utf-8", newline="") as s:
        out = csv.writer(s, lineterminator="\n")
        out.writerow(names)
        out.writerows(rows)


def run(reference, candidate, out, tolerance):
    before, after = reference.read_bytes(), candidate.read_bytes()
    report, evidence, details = compare(json.loads(before), json.loads(after), tolerance)
    report["reference_sha256"] = hashlib.sha256(before).hexdigest()
    report["candidate_sha256"] = hashlib.sha256(after).hexdigest()
    out.mkdir(parents=True, exist_ok=False)
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
                                   encoding="utf-8")
    blocks = report["by_dataset"]
    save_table(out/"by_dataset.csv", blocks[0].keys(), [r.values() for r in blocks])
    save_table(out/"records.csv", [*KEY, "result", "fields_checked", "max_abs_error", "differences"],
               evidence)
    save_table(out/"differences.csv", [*KEY, "field", "reference", "rebuilt"], details)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("--reference", type=Path, default=ROOT/"tensor_records.json")
    p.add_argument("--output", type=Path, required=True, help="Choose a new directory")
    p.add_argument("--atol", type=float, default=1e-8)
    args = p.parse_args()
    report = run(args.reference, args.candidate, args.output, args.atol)
    print(json.dumps({"passed":report["passed"], **report["totals"]}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
