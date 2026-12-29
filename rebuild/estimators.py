"""Window-level estimators. No function reads reference results."""
import math
import numpy as np
from scipy.special import ndtr
from numba import njit

SCALES = (2, 3, 4, 5)
ALL = ((1, 1), (2, 1), (3, 1), (4, 1)) + tuple(
    (k, scale) for k in (5, 6) for scale in SCALES
)
DEVELOPMENT = ((1, 1), (3, 1), (4, 1))


@njit(cache=True)
def ordinal(x):
    counts = np.zeros(8, dtype=np.int64)
    n = 0
    for j in range(2, x.size):
        a, b, c = x[j-2], x[j-1], x[j]
        if np.isfinite(a) and np.isfinite(b) and np.isfinite(c):
            # Stable time order breaks ties.
            counts[int(a > b) + 2*int(b > c) + 4*int(a > c)] += 1
            n += 1
    h = 0.0
    if n == 0:
        return np.nan, n
    for v in counts:
        if v:
            h -= (v/n) * math.log(v/n)
    return h / math.log(6), n


@njit(cache=True)
def matches(x, radius, fuzzy):
    """Use the same starts for m=2 and m+1=3. Exclude self-pairs and gaps.

    Memory is linear in window length. Fuzzy templates are centered
    independently at both lengths. A running scale prevents log(0).
    """
    if x.size < 4 or radius <= 0 or not math.isfinite(radius):
        return np.nan, np.nan
    a = np.empty((x.size, 7))
    n = 0
    for j in range(x.size - 2):
        p, q, r = x[j], x[j+1], x[j+2]
        if not (np.isfinite(p) and np.isfinite(q) and np.isfinite(r)):
            continue
        a[n, 0], a[n, 1], a[n, 2] = p, q, r
        avg = (p+q+r)/3
        a[n, 3] = (p-q)*0.5
        a[n, 4], a[n, 5], a[n, 6] = p-avg, q-avg, r-avg
        n += 1
    nb, na = 0, 0
    sb, sa = 0.0, 0.0
    mb, ma = -np.inf, -np.inf
    for i in range(n-1):
        for j in range(i+1, n):
            if abs(a[i, 0]-a[j, 0]) <= radius and abs(a[i, 1]-a[j, 1]) <= radius:
                nb += 1
                if abs(a[i, 2]-a[j, 2]) <= radius:
                    na += 1
            if not fuzzy:
                continue
            dy = max(abs(a[i, 4]-a[j, 4]), abs(a[i, 5]-a[j, 5]), abs(a[i, 6]-a[j, 6]))
            b = -((a[i, 3]-a[j, 3])/radius)**2
            y = -(dy/radius)**2
            if b > mb:
                sb = sb*math.exp(mb-b)+1.0
                mb = b
            else:
                sb += math.exp(b-mb)
            if y > ma:
                sa = sa*math.exp(ma-y)+1.0
                ma = y
            else:
                sa += math.exp(y-ma)
    return (-math.log(na/nb) if na else np.nan,
            mb + math.log(sb) - ma - math.log(sa) if sa and sb else np.nan)


def block_mean(x, scale, start=0):
    n = (len(x)-start)//scale
    if n <= 0:
        return np.empty(0)
    return x[start:start+n*scale].reshape(n, scale).mean(axis=1)


def distribution(x, mean, sd):
    if not (sd > 0):
        return None
    finite = np.isfinite(x)
    pairs = finite[:-1] & finite[1:]
    if not pairs.any():
        return None
    classes = np.zeros(len(x), dtype=int)
    classes[finite] = np.minimum((6 * ndtr((x[finite]-mean)/sd)).astype(int), 5)
    counts = np.bincount(6*classes[:-1][pairs]+classes[1:][pairs], minlength=36)
    return counts / counts.sum()


def dispersion(prob):
    if prob is None:
        return np.nan
    p = prob[prob > 0]
    return float(-np.dot(p, np.log(p))/np.log(36))


def evaluate(x, methods):
    """Yield (method, scale), value, support. Undefined values stay missing."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    if (1, 1) in methods:
        h, count = ordinal(x)
        yield (1, 1), h, count >= 30
    if len(methods) == 1 and methods[0] == (1, 1):
        return
    finite = x[np.isfinite(x)]
    if finite.size < 2:
        for key in methods:
            if key != (1, 1):
                yield key, np.nan, False
        return
    mean, sd = finite.mean(), finite.std()
    if (2, 1) in methods:
        yield (2, 1), dispersion(distribution(x, mean, sd)), finite.size >= 100
    if (3, 1) in methods or (4, 1) in methods:
        se, fe = matches(x, 0.2*sd, (4, 1) in methods)
        if (3, 1) in methods:
            yield (3, 1), se, finite.size >= 100
        if (4, 1) in methods:
            yield (4, 1), fe, finite.size >= 100
    for scale in SCALES:
        if (5, scale) not in methods and (6, scale) not in methods:
            continue
        coarse = block_mean(x, scale)
        size = np.isfinite(coarse).sum()
        if (5, scale) in methods:
            se, _ = matches(coarse, 0.2*sd, False)
            yield (5, scale), se, size >= 100
        if (6, scale) in methods:
            probs = []
            if size >= 100 and sd > 0:
                for shift in range(scale):
                    a = block_mean(x, scale, shift) if shift else coarse
                    if np.isfinite(a).sum() < 100:
                        break
                    prob = distribution(a, mean, sd)
                    if prob is None:
                        break
                    probs.append(prob)
            valid = len(probs) == scale
            yield (6, scale), dispersion(np.mean(probs, axis=0)) if valid else np.nan, valid
