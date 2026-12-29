"""Batched numerical implementation of the window rules in estimators.py."""
import math
import numpy as np
from numba import njit, prange
from .aggregate import Collector
from .estimators import ordinal, matches, ALL, DEVELOPMENT


@njit(cache=True)
def dispersion_counts(x, mu, sd, bins):
    bins[:] = 0.
    previous = -1
    pairs = 0
    for t in x:
        if not math.isfinite(t):
            previous = -1
            continue
        z = (t-mu)/sd
        c = min(5, int(3*(1+math.erf(z*math.sqrt(.5)))))
        if previous >= 0:
            bins[6*previous+c] += 1
            pairs += 1
        previous = c
    if pairs:
        bins /= pairs
    return pairs


@njit(cache=True)
def de(counts):
    s = 0.
    for p in counts:
        if p > 0:
            s -= p*math.log(p)
    return s/math.log(36.)


@njit(cache=True)
def sample_entropy(x, r):
    if len(x) < 4 or not (r > 0):
        return np.nan
    # A sorted first component lets us skip pairs beyond the matching radius.
    # Both template lengths use the same valid starts.
    if len(x) < 110:
        return matches(x, r, False)[0]
    valid = np.isfinite(x)
    starts = np.where(valid[2:] & valid[1:-1] & valid[:-2])[0]
    indices = starts[np.argsort(x[starts])]
    p = x[indices]
    q = x[indices+1]
    v = x[indices+2]
    nb, na = 0, 0
    for i in range(len(p)):
        for j in range(i+1, len(p)):
            if p[j]-p[i] > r:
                break
            if abs(q[j]-q[i]) <= r:
                nb += 1
                if abs(v[j]-v[i]) <= r:
                    na += 1
    return -math.log(na/nb) if na else np.nan


@njit(cache=True)
def additional(x, mu, sd, out, support):
    if len(x) < 2 or not (sd > 0.):
        return
    counts = np.empty(36)
    if dispersion_counts(x, mu, sd, counts):
        out[1] = de(counts)
    for scale in range(2, 6):
        probabilities = np.zeros(36)
        a = np.empty(len(x)//scale)
        for shift in range(scale):
            n = (len(x)-shift)//scale
            ok = 0
            for m in range(n):
                total = 0.
                for r in range(scale):
                    total += x[m*scale+shift+r]
                a[m] = total/scale
                if math.isfinite(a[m]):
                    ok += 1
            if shift == 0:
                out[scale+2] = sample_entropy(a[:n], .2*sd)
                support[scale+2] = ok >= 100
            if ok < 100 or not dispersion_counts(a[:n], mu, sd, counts):
                break
            probabilities += counts
            if shift == scale-1:
                out[scale+6] = de(probabilities/scale)
                support[scale+6] = True


@njit(cache=True, parallel=True)
def compute(data, offsets, results, supported, stats, use_cuda, all_methods):
    for i in prange(len(offsets)-1):
        x = data[offsets[i]:offsets[i+1]]
        row, sup = results[i], supported[i]
        row[0], n = ordinal(x)
        sup[0] = n >= 30
        count = 0
        for a in x:
            if math.isfinite(a):
                count += 1
        if count < 2:
            continue
        sup[1], sup[2], sup[3] = count >= 100, count >= 100, count >= 100
        mu, sd = stats[i, 0], stats[i, 1]
        if math.isnan(mu):
            finite = x[np.isfinite(x)]
            mu = finite.mean()
            sd = finite.std()
            stats[i, 0], stats[i, 1] = mu, sd
        if not use_cuda:
            row[2], row[3] = matches(x, .2*sd, True)
        if all_methods:
            additional(x, mu, sd, row, sup)


@njit(cache=True)
def accumulate(indices, gates, values, supported, totals):
    for a in range(len(indices)):
        group = indices[a]
        technical, unknown = gates[a] == 1, gates[a] == -1
        for b in range(12):
            z = values[a, b]
            v = totals[group, b]
            v[0] += 1
            v[1] += 1
            v[4] += technical
            v[6] += unknown
            if math.isfinite(z):
                v[2] += 1
                v[7] += z
                if supported[a, b]:
                    v[3] += 1
                    v[8] += z
                    if technical:
                        v[5] += 1
                        v[9] += z


def compute_batch(windows, device=None, all_methods=True):
    sizes = np.fromiter(map(len, windows), np.int64)
    offsets = np.r_[0, sizes.cumsum()]
    data = np.concatenate(windows)
    n = len(windows)
    results = np.full((n, 12), np.nan)
    supported = np.zeros_like(results, dtype=np.bool_)
    stats = np.full((n, 2), np.nan)
    # NumPy's pairwise summation matters at ties in the dispersion classes.
    if sizes.min() == sizes.max() and sizes[0] > 0 and np.isfinite(data).all():
        mat = data.reshape(n, -1)
        stats[:, 0], stats[:, 1] = mat.mean(axis=1), mat.std(axis=1)
    else:
        for i, x in enumerate(windows):
            finite = x[np.isfinite(x)]
            if len(finite) > 1:
                stats[i] = (np.mean(finite), np.std(finite))
    compute(data, offsets, results, supported, stats, device is not None, all_methods)
    if device is not None:
        parts = []
        starts = [0]
        for x in windows:
            y = np.lib.stride_tricks.sliding_window_view(x, 3) if len(x) >= 3 else np.empty((0, 3))
            if not np.isfinite(x).all():
                y = y[np.isfinite(y).all(axis=1)]
            parts.append(y)
            starts.append(starts[-1]+len(y))
        sums = device.compute(np.concatenate(parts), np.asarray(starts), stats[:, 1]*.2)
        valid = (sums[:, 1] > 0)
        results[valid, 2] = -np.log(sums[valid, 1]/sums[valid, 0])
        stable = (sums[:, 2] > 1e-220) & (sums[:, 3] > 1e-220)
        results[stable, 3] = np.log(sums[stable, 2])-np.log(sums[stable, 3])
        for i in np.flatnonzero(~stable):
            results[i, 3] = matches(windows[i], .2*stats[i, 1], True)[1]
    return results, supported


class BatchedCollector(Collector):
    """Group windows by size for bounded memory. Never merge sources or conditions."""
    def __init__(self, *args, use_cuda=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.queues = {}
        self.batches = 0
        self.device = None
        if use_cuda:
            from .cuda_pairs import Device
            self.device = Device()

    def _accept(self, subject, j, d, x, gate, variant, snr, cohort):
        methods = self.methods(cohort)
        if len(methods) == 1:
            return super()._accept(subject, j, d, x, gate, variant, snr, cohort)
        self.window_count += 1
        scale = 0 if len(x) < 270 else (1 if len(x) <= 900 else (2 if len(x) <= 1700 else 3))
        if scale not in self.queues:
            self.queues[scale] = ([], [], [], {})
        windows, indices, gates, lookup = self.queues[scale]
        key = (subject, j, d, variant, snr, cohort)
        indices.append(lookup.setdefault(key, len(lookup)))
        gates.append(-1 if gate is None else int(bool(gate)))
        windows.append(np.array(x, dtype=np.float64, copy=True))
        if len(windows) >= (8192, 1024, 384, 96)[scale]:
            self._finish(scale)

    def _finish(self, scale):
        windows, idx, gates, lookup = self.queues.pop(scale)
        methods = self.methods("")
        gpu = self.device if scale else None
        vals, support = compute_batch(windows, gpu, methods == ALL)
        totals = np.zeros((len(lookup), 12, 10))
        accumulate(np.asarray(idx), np.asarray(gates), vals, support, totals)
        for (subject, j, d, variant, snr, cohort), n in lookup.items():
            for k, level in methods:
                key = self.i, j, k, cohort, d, variant, level, snr
                v = self.stats[key][subject]
                sums = totals[n, ALL.index((k, level))]
                for a in range(10):
                    v[a] += int(sums[a]) if a < 7 else float(sums[a])
        self.batches += 1
        if self.batches % 100 == 0:
            print(f"Dataset {self.i:02}  {self.window_count:,} series windows", flush=True)

    def flush(self):
        for scale in sorted(self.queues):
            self._finish(scale)

    def records(self):
        self.flush()
        return super().records()
