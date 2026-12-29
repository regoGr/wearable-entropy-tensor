"""Offline checks. All test inputs are synthetic."""
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from scipy.spatial.distance import pdist
from scipy.special import logsumexp
from .aggregate import Collector, masks, tensor
from .estimators import ALL, block_mean, evaluate, matches, ordinal
from .signals import inner_zip
from .waveforms import unpack212
from . import development
from .__main__ import indexed, equal


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(117).normal(size=700)

    def test_chronological_ties(self):
        self.assertEqual(ordinal(np.ones(32)), (0., 30))

    def test_never_join_through_gap(self):
        h, n = ordinal(np.array([0., 1., 2., np.nan, 2., 1., 0.]))
        self.assertEqual(n, 2)
        self.assertAlmostEqual(h, math.log(2)/math.log(6))
        np.testing.assert_allclose(block_mean(np.array([1., 2., np.nan, 3., 4.]), 2), [1.5, np.nan])

    def test_short_series(self):
        for n in (0, 1, 2, 3, 4, 12):
            vals = list(evaluate(self.x[:n], ALL))
            self.assertEqual(len(vals), 12)
            self.assertFalse(any(ok for _, _, ok in vals))

    def test_reference_distances(self):
        x = self.x.copy()
        x[12] = np.nan
        r = .2*np.nanstd(x)
        a = np.lib.stride_tricks.sliding_window_view(x, 3)
        a = a[np.isfinite(a).all(axis=1)]
        b = a[:, :2]
        count = lambda m: (pdist(m, "chebyshev") <= r).sum()
        log_sum = lambda m: logsumexp(-(pdist(m-m.mean(axis=1, keepdims=True), "chebyshev")/r)**2)
        se, fe = matches(x, r, True)
        self.assertAlmostEqual(se, -math.log(count(a)/count(b)), places=10)
        self.assertAlmostEqual(fe, log_sum(b)-log_sum(a), places=10)

    def test_scales(self):
        values = dict((p, (h, valid)) for p, h, valid in evaluate(self.x, ALL))
        self.assertEqual(set(values), set(ALL))
        for key, (h, valid) in values.items():
            self.assertTrue(np.isfinite(h) and valid, key)
            if key[0] in (1, 2, 6):
                self.assertTrue(0 <= h <= 1)
        small = {key: ok for key, _, ok in evaluate(self.x[:200], ALL)}
        self.assertTrue(small[(5, 2)])
        self.assertFalse(small[(6, 2)])  # offset one provides just 99 elements

    def test_missingness(self):
        masked = list(masks(self.x[:100], 7, "window", False))
        self.assertEqual([np.isnan(y).sum() for _, y in masked], [5, 20, 5, 20])
        for (label, y), (_, z) in zip(masked, masks(self.x[:100], 7, "window", False)):
            np.testing.assert_equal(y, z)
            if label.startswith("block"):
                self.assertTrue((np.diff(np.flatnonzero(np.isnan(y))) == 1).all())

    def test_known_zero_unknown_and_empty(self):
        c = Collector(1, pe_only=True, repeats=32)
        c.add("a", 6, 60, self.x, None)
        c.add("b", 9, 60, self.x, False)
        item = tensor(c.records())
        _, rows = indexed(item)
        a, b = rows.values()
        self.assertEqual(a["status"], "unknown")
        self.assertIsNone(a["technical"])
        self.assertIsNone(a["eligible_source_fraction_mean"])
        self.assertEqual(b["status"], "zero")
        self.assertEqual(b["eligible_source_fraction_mean"], 0)
        self.assertEqual(item["counts"]["absent"], 21*114*6-2)
        with self.assertRaises(ValueError):
            tensor(c.records()+c.records())

    def test_subject_weights_and_empty_slots(self):
        c = Collector(17, pe_only=True, repeats=32)
        c.add("a", 91, 60, self.x, True)
        c.add("b", 91, 60, self.x, False)
        c.empty("b", 91, 60, 2)
        obj = tensor(c.records())
        row = dict(zip(obj["fields"], obj["records"][0]))
        self.assertEqual(row["eligible_source_fraction_mean"], .5)
        self.assertEqual(row["eligible_pooled_window_fraction"], .25)
        self.assertIsNone(row["eligible_ci_low"])
        self.assertIsNone(row["finite_ci_high"])
        self.assertEqual(row["observed_evaluations"], 2)
        self.assertEqual(row["evaluations"], 4)
        self.assertFalse(equal(None, 0, 1e-8))

    def test_wfdb_sign(self):
        values = np.array([-2048, -1, 0, 2047], dtype=int)
        raw = bytearray()
        for a, b in values.reshape(-1, 2):
            raw.extend((a & 255, ((a >> 8) & 15) | ((b >> 4) & 240), b & 255))
        np.testing.assert_equal(unpack212(raw, 4), values)

    def test_stream_cleanup(self):
        inner = io.BytesIO()
        with ZipFile(inner, "w") as tmp:
            tmp.writestr("ok.txt", b"stream")
        main = io.BytesIO()
        with ZipFile(main, "w") as tmp:
            tmp.writestr("inner.zip", inner.getvalue())
        with ZipFile(main) as src:
            with inner_zip(src, "inner.zip") as tmp:
                self.assertEqual(tmp.read("ok.txt"), b"stream")
            self.assertIsNone(tmp.fp)

    def test_synthetic_raw_to_tensor(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"source.zip"
            y = np.sin(np.arange(7500)*.08)
            raw = "II,PLETH\n" + "".join(f"{x},{-x}\n" for x in y)
            with ZipFile(path, "w") as source:
                source.writestr("trial/bidmc_01_Signals.csv", raw)
                source.writestr("trial/bidmc01.hea", "bidmc01 2 125 7500\n# /s001/")
            collector = Collector(1, repeats=32)
            development.run([path], collector)
            t = tensor(collector.records())
            self.assertEqual(t["counts"]["occupied"], 12)
            self.assertEqual(t["counts"]["records"], 36)
            self.assertEqual(t["counts"]["record_status"], {"unknown": 36})
            json.dumps(t, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
