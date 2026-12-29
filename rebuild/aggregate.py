"""Equal-source aggregation and condition-level uncertainty."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import math

import numpy as np

from .estimators import ALL, DEVELOPMENT, evaluate

SCHEMA = json.loads(Path(__file__).with_name("schema.json").read_text(encoding="utf-8"))
LEGACY = {1, 2, 3, 4, 9}
COHORT = {1: "development", 2: "development", 3: "development",
          4: "WESAD_development", 9: "development"}
STAGES = ("observed", "finite", "supported", "technical", "eligible")
LABELS = ("finite", "supported", "eligible")


def random_stream(seed, key):
    digest = sha256(f"{seed}:{key}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def masks(x, seed, identifier, legacy):
    """Perturb one selected window per source segment without changing its grid."""
    for kind, levels in (("random", (.05,) if legacy else (.05, .2)),
                         ("block", (.2,) if legacy else (.05, .2))):
        for p in levels:
            tag = f"{kind}_missing"
            if legacy:
                rng = random_stream(seed, f"{identifier}:{tag}")
            else:
                digest = sha256(f"{identifier}{tag}{p}".encode()).digest()
                rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            y = x.copy()
            n = round(len(y)*p)
            if n and kind == "block":
                k = rng.integers(0, len(y)-n+1)
                y[k:k+n] = np.nan
            elif n:
                y[rng.choice(len(y), n, replace=False)] = np.nan
            yield f"{tag}_{p}", y
            if legacy:
                # Three procedures share one condition label in the study.
                finite = np.isfinite(y)
                indices = np.arange(len(y))
                fill = np.interp(indices, indices[finite], y[finite]) if finite.sum() >= 2 else y
                yield f"{tag}_{p}", fill
                yield f"{tag}_{p}", y[finite]


def sort_key(key):
    i, j, k, cohort, duration, variant, scale, snr = key
    # Each representation has one modality within a cohort.
    return (SCHEMA["axes"]["datasets"][i-1]["id"], cohort,
            SCHEMA["axes"]["sensors"][j-1]["representation"],
            math.inf if duration is None else duration, variant,
            SCHEMA["axes"]["methods"][k-1]["id"], scale,
            math.inf if snr is None else snr)


def combine(groups, repeats=2000, bootstrap_seed=20261116):
    """Resample sources in the fixed analysis order, then reorder for display."""
    rng = np.random.default_rng(bootstrap_seed)
    for key in sorted(groups, key=sort_key):
        yield summarize(key, groups[key], repeats, rng)


def summarize(key, groups, repeats, rng):
    i, j, k, cohort, duration, variant, scale, snr = key
    v = np.asarray([groups[z] for z in sorted(groups, key=str)]
                   if isinstance(groups, dict) else groups, dtype=float)
    total = v.sum(axis=0)
    n, obs, finite, supported, technical, eligible, unknown = map(int, total[:7])
    if not (n > 0 and 0 <= eligible <= supported <= finite <= obs <= n
            and 0 <= technical <= n and eligible <= technical and unknown in (0, n)):
        raise ValueError(f"Inconsistent window accounting at {key}")
    row = dict(i=i, j=j, k=k, analysis_cohort=cohort, duration=duration,
               variant=variant, scale=scale, snr_db=snr, sources=len(groups),
               evaluations=n, observed_evaluations=obs, finite=finite, supported=supported,
               technical=None if unknown else technical, eligible=None if unknown else eligible,
               unknown_gate_evaluations=unknown, unknown_gate_fraction=unknown/n,
               status="unknown" if unknown else ("positive" if eligible else "zero"))
    fractions = v[:, 1:6] / v[:, :1]
    for a, stage in enumerate(STAGES):
        missing = unknown and stage in ("technical", "eligible")
        row[stage+"_source_fraction_mean"] = None if missing else float(fractions[:, a].mean())
        row[stage+"_fraction_sources"] = 0 if missing else len(v)
        lo, hi = None, None
        if not missing and len(v) >= 5:
            draws = rng.choice(fractions[:, a], (repeats, len(v)), replace=True)
            lo, hi = map(float, np.quantile(draws.mean(axis=1), [.025, .975]))
        row[stage+"_ci_low"] = lo
        row[stage+"_ci_high"] = hi
        row[stage+"_pooled_window_fraction"] = None if missing else float(total[a+1]/n)
    for a, (label, pos) in enumerate(zip(LABELS, (2, 3, 5))):
        keep = v[:, pos] > 0
        row["sources_with_"+label+"_value"] = int(keep.sum())
        row["mean_source_"+label] = float((v[keep, 7+a]/v[keep, pos]).mean()) if keep.any() else None
    return [row[f] for f in SCHEMA["fields"]]


class Collector:
    def __init__(self, dataset, seed=20261006, repeats=2000, smoke=False, pe_only=False):
        self.i = dataset
        self.seed = seed
        self.repeats = repeats
        self.smoke = smoke
        self.pe_only = pe_only
        self.stats = defaultdict(lambda: defaultdict(lambda: [0]*10))
        self.window_count = 0

    def methods(self, cohort):
        if self.pe_only or cohort == "external_EDABE_Test":
            return ((1, 1),)
        return DEVELOPMENT if self.i in LEGACY else ALL

    def empty(self, subject, j, duration, count):
        """Scheduled windows without an observation, retained in the denominator."""
        if count < 0:
            raise ValueError("Negative number of empty windows")
        for k, scale in self.methods("exploratory"):
            key = self.i, j, k, "exploratory", float(duration), "baseline", scale, None
            self.stats[key][subject][0] += int(count)
        self.window_count += int(count)

    def add(self, subject, j, duration, values, technical, variant="baseline", *,
            probe=None, snr=None, cohort=None):
        x = np.asarray(values, dtype=float).reshape(-1)
        cohort = cohort or COHORT.get(self.i, "exploratory")
        d = None if duration is None else float(duration)
        self._accept(subject, j, d, x, technical, variant, snr, cohort)
        if probe is not None:
            self.controls(subject, j, d, x, technical, probe, snr, cohort)

    def controls(self, subject, j, d, x, technical, probe, snr=None, cohort="exploratory"):
        legacy = self.i in LEGACY
        prefix = SCHEMA["axes"]["sensors"][j-1]["representation"]
        identifier = str(probe) if legacy or self.i in (16, 17) else prefix + str(probe)
        for label, y in masks(x, self.seed, identifier, legacy):
            gate = technical if legacy else bool(technical and len(y) and np.isfinite(y).all())
            self._accept(subject, j, d, y, gate, label, snr, cohort)

    def _accept(self, subject, j, d, x, gate, variant, snr, cohort):
        self.window_count += 1
        for (k, scale), value, enough in evaluate(x, self.methods(cohort)):
            key = self.i, j, k, cohort, d, variant, scale, snr
            v = self.stats[key][subject]
            finite = math.isfinite(value)
            supported = finite and bool(enough)
            eligible = supported and bool(gate)
            v[0] += 1
            v[1] += 1
            v[2] += int(finite)
            v[3] += int(supported)
            v[4] += int(bool(gate))
            v[5] += int(eligible)
            v[6] += int(gate is None)
            if finite:
                v[7] += float(value)
            if supported:
                v[8] += float(value)
            if eligible:
                v[9] += float(value)

    def records(self):
        if not self.stats:
            raise ValueError(f"No windows for dataset {self.i}. Check archive format.")
        return list(combine(self.stats, self.repeats))


def tensor(records):
    cells = {tuple(row[:3]) for row in records}
    pairs = {tuple(row[:2]) for row in records}
    groups = {(r[0], r[1], r[4], r[5], r[6], r[8]) for r in records}
    if len({tuple(r[:3]+r[4:9]) for r in records}) != len(records):
        raise ValueError("Duplicate condition")
    axes = SCHEMA["axes"]
    nd, ns, nm = (len(axes[a]) for a in ("datasets", "sensors", "methods"))
    if any(not (1 <= i < nd and 1 <= j <= ns and 1 <= k <= nm) for i, j, k in cells):
        raise ValueError("Invalid coordinate or data in the descriptive-only dataset")
    totals = dict(datasets=nd, sensors=ns, methods=nm, occupied=len(cells),
                  absent=nd*ns*nm-len(cells), dataset_sensor_pairs=len(pairs),
                  condition_groups=len(groups), records=len(records),
                  record_status=dict(Counter(r[3] for r in records)))
    def order(row):
        return (*row[:3], row[4], row[6], row[5] or 0, row[7],
                -math.inf if row[8] is None else row[8])
    return dict(SCHEMA, counts=totals, records=sorted(records, key=order))
