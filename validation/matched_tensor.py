"""Equal-dataset comparison of waveforms and the corresponding derived intervals."""
from pathlib import Path
import argparse
import json
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "validation" / "results"
TIMES = (30, 60, 120)
SCALING = (1, 1, 1, 1, 2, 2)
METHODS = ("PE", "DE", "SampEn", "FuzzyEn", "MSE", "RCMDE")


def matched_rows(source=ROOT / "tensor_records.json"):
    payload = source.read_bytes()
    expected, name = source.with_suffix(".sha256").read_text(encoding="ascii").split()
    if name != source.name or hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Tensor checksum mismatch")
    tensor = json.loads(payload)
    sensors = {v["j"]: v for v in tensor["axes"]["sensors"]}
    index = {(v["idea_id"], v["representation"]): j for j, v in sensors.items()}
    eligible = {}
    series = set()
    for values in tensor["records"]:
        row = dict(zip(tensor["fields"], values, strict=True))
        i, j, k = (row[c] for c in ("i", "j", "k"))
        if row["variant"] != "baseline" or row["snr_db"] is not None or i == 6:
            continue
        if row["duration"] not in TIMES or row["scale"] != SCALING[k-1]:
            continue
        if row["status"] == "unknown":
            continue
        key = i, j, k, int(row["duration"])
        if key in eligible:
            raise ValueError(f"Duplicate condition {key}")
        eligible[key] = row
        series.add((i, j))
    rows = []
    for i, wave in sorted(series):
        info = sensors[wave]
        name = info["representation"]
        if not name.endswith("_wave_25Hz"):
            continue
        evt = index.get((info["idea_id"], name.removesuffix("_wave_25Hz") + "_interval"))
        if not evt:
            continue
        keys = [(i, j, k, t) for j in (wave, evt) for k in range(1, 7) for t in TIMES]
        if not all(key in eligible for key in keys):
            continue
        for t in TIMES:
            block = [eligible[key] for key in keys if key[3] == t]
            if len({(r["analysis_cohort"], r["sources"], r["evaluations"]) for r in block}) > 1:
                raise ValueError(f"Different denominators in {i}/{wave}/{evt} at {t}")
            for k, method in enumerate(METHODS, 1):
                a, b = (eligible[i, j, k, t] for j in (wave, evt))
                u, v = (r["eligible_source_fraction_mean"] for r in (a, b))
                rows.append(dict(i=i, modality=info["idea_id"], wave_j=wave, interval_j=evt,
                                 duration=t, method=method, scale=SCALING[k-1],
                                 sources=a["sources"], windows=a["evaluations"],
                                 waveform=u, intervals=v, difference_pp=100*(u-v),
                                 wave_eligible=a["eligible"], interval_eligible=b["eligible"],
                                 interval_supported=b["supported"], interval_finite=b["finite"]))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tensor", type=Path, default=ROOT/"tensor_records.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or OUT
    if args.tensor.resolve() != (ROOT/"tensor_records.json").resolve() and out.resolve() == OUT.resolve():
        parser.error("Use --out to keep reconstructed results separate from the supplied tables")
    out.mkdir(exist_ok=True, parents=True)
    f = matched_rows(args.tensor)
    if len(f) != 450 or f.i.nunique() != 9 or len(f.drop_duplicates(["i", "wave_j"])) != 25:
        raise ValueError("Expected 25 pairs across nine datasets and 450 comparisons")
    f.to_csv(out / "matched_channels.csv", index=False)
    group = f.groupby(["duration", "method", "i"])[["waveform", "intervals", "difference_pp"]].mean().reset_index()
    group.to_csv(out / "matched_datasets.csv", index=False)
    result = []
    for (duration, method), df in group.groupby(["duration", "method"]):
        cells = f[(f.duration == duration) & (f.method == method)]
        estimates = df.difference_pp.to_numpy()
        omitted = (estimates.sum() - estimates) / (len(estimates) - 1)
        result.append(dict(duration=duration, method=method, datasets=len(df), pairs=len(cells),
                           wave_percent=100*df.waveform.mean(), interval_percent=100*df.intervals.mean(),
                           difference_pp=estimates.mean(), loo_min_pp=omitted.min(), loo_max_pp=omitted.max(),
                           min_pp=estimates.min(), max_pp=estimates.max(), larger=int((estimates>0).sum()),
                           n_zero_intervals=int((cells.intervals == 0).sum()),
                           n_zero_supported=int((cells.interval_supported == 0).sum()),
                           channel_weighted_pp=cells.difference_pp.mean()))
    result = pd.DataFrame(result)
    result.to_csv(out / "matched_summary.csv", index=False)
    print(f.drop_duplicates(["i","wave_j"]).groupby(["i","modality"]).size())
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
