"""Small, deterministic checks. No recordings or reference tensor are used."""
import math
import unittest
from hashlib import sha256

import numpy as np
import pandas as pd

from .aggregate import Collector, combine, masks, tensor
from .batch import BatchedCollector
from .signals import event_window, waveform, eda, legacy_intervals, filtered_eda, rate
from .wearables import PhysicalWindows, ibi_export, lab_series, ppi_segment, regular_clock, time_grid
from .waveforms import PendingWindows


class ProtocolTests(unittest.TestCase):
    def test_audit_detects_changes(self):
        import copy
        from .audit import compare
        c = Collector(5, pe_only=True)
        c.add("a", 9, 60, np.arange(80.), True)
        source = tensor(c.records())
        other = copy.deepcopy(source)
        self.assertTrue(compare(source, other)[0]["passed"])
        row = other["records"][0]
        row[43] += 1e-12
        summary = compare(source, other)[0]
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["totals"]["exact"], 0)
        self.assertFalse(compare(source, other, 0)[0]["passed"])
        row[10] += 1
        self.assertFalse(compare(source, other, 2)[0]["passed"])
        row[1] += 1
        counts = compare(source, other)[0]["totals"]
        self.assertEqual((counts["missing"], counts["extra"]), (1, 1))
        other["records"].append(row)
        with self.assertRaises(ValueError):
            compare(source, other)

    def test_mask_identity(self):
        record = "ECG_intervalsubject:ECG:chunk000"
        x = np.arange(120, dtype=float)
        for label, a in masks(x, 1, record, False):
            tag, level = label.rsplit("_", 1)
            key = (record+tag+level).encode()
            rng = np.random.default_rng(int.from_bytes(sha256(key).digest()[:8], "little"))
            n = round(len(x)*float(level))
            if tag == "random_missing":
                expected = np.sort(rng.choice(len(x), n, replace=False))
            else:
                expected = np.arange(n)+rng.integers(0, len(x)-n+1)
            np.testing.assert_array_equal(np.flatnonzero(~np.isfinite(a)), expected)

    def test_bootstrap_order_and_skip(self):
        c = Collector(5, pe_only=True)
        for s in reversed(range(8)):
            for j, gate in [(6, None), (9, s % 2 == 1)]:
                for z in range(7):
                    x = np.arange(6 if z > s else 64, dtype=float)
                    c.add(str(s), j, 60, x, gate)
        reference = {}
        rng = np.random.default_rng(20261116)
        for j in [6, 9]:
            stages = [np.ones(8), np.ones(8), np.minimum(np.arange(1, 9)/7, 1.)]
            if j == 9:
                stages += [np.arange(8) % 2, stages[2]*(np.arange(8) % 2)]
            for i, data in enumerate(stages):
                boot = rng.choice(data, (2000, 8), replace=True).mean(axis=1)
                reference[j, i] = np.percentile(boot, [2.5, 97.5])
        for row in combine(c.stats):
            for i in range(5):
                pair = row[20+5*i:22+5*i]
                if (row[1], i) in reference:
                    np.testing.assert_allclose(pair, reference[row[1], i], atol=1e-14, rtol=0)
                else:
                    self.assertEqual(pair, [None, None])

    def test_timing_and_repeated_headers(self):
        raw = b"10,IBI\n1,.5\n2,.9\n11,IBI\n1,.9\n2,1\n2,1.1\n"
        epoch, t, x = ibi_export(raw, False)
        self.assertEqual(epoch, 10)
        np.testing.assert_array_equal(t, [1, 2, 3])
        np.testing.assert_equal(x, [.5, .9, np.nan])
        f = pd.DataFrame({"date":["2024-01-01"]*4,
                          "time":["10:00:00", "10:02:00", "10:02:00", "10:03:00"],
                          "value":[1, 2, 4, 5]})
        np.testing.assert_equal(time_grid(f, 60), [1., np.nan, np.nan, 5.])
        v = pd.DataFrame({"timestamp":[0, 0, 1000, 4000], "ppg":[1, 3, 2, 3]})
        np.testing.assert_equal(regular_clock(v, "GalaxyWatch", "ppg", 1),
                                [np.nan, 2., np.nan, np.nan, 3.])

    def test_lab_series_index_and_gap(self):
        import struct
        def buffer(a):
            x = a.tobytes()
            return b"B"+struct.pack("<I", len(x))+x
        ix = buffer(np.array([16, 32, 64], dtype="<i8"))
        signal = buffer(np.array([2., 7., 8.], dtype="<f8"))
        raw = b"\x80\x04("+ix+signal+ix+b"t."
        np.testing.assert_equal(lab_series(raw, 16), [2., 7., np.nan, 8.])
        with self.assertRaises(ValueError):
            lab_series(b"\x80\x04("+ix+signal+signal+b"t.", 16)

    def test_device_invalid_status(self):
        f = pd.DataFrame({"timestamp":[0, 1000, 2000, 3000],
                          "status":[0, -999, 0, 0], "ppg":[1, 2, 3, 4]})
        np.testing.assert_equal(regular_clock(f, "GalaxyWatch", "ppg", 1),
                                [1., np.nan, 3., 4.])

    def test_interval_endpoints_and_flags(self):
        t = np.array([1.1, 2., 3., 4., 7., 8., 9.])
        x = np.ones(len(t))
        blocked = np.array([False, False, True, False, False, False, False])
        v, gate = event_window(t, x, 1., 9., 0, 6, blocked)
        np.testing.assert_equal(v, [1., 1., 1., np.nan, 1., 1.])
        self.assertFalse(gate)
        for end in range(len(t)):
            a = event_window(t, x, 1., t[end], 0, end, blocked)
            b = ppi_segment(t, x, blocked, 1., 0, end)
            np.testing.assert_equal(a[0], b[0])
            self.assertEqual(a[1], b[1])

    def test_unique_support_and_first_minute(self):
        out = Collector(18, pe_only=True)
        w = PhysicalWindows(out)
        data = np.linspace(0., 1., 60)
        w.session(10., "session1")
        w.add("s", 58, 60, data, True, probe="session1:chunk000")
        w.add("s", 58, 60, data, True)
        w.session(70., "session2")
        w.add("s", 58, 60, data, True, probe="session2:chunk000")
        w.session(70., "session3")
        w.add("s", 58, 60, data, True, probe="session3:chunk000")
        rows = out.records()
        self.assertEqual(len(rows), 5)
        self.assertEqual({r[10] for r in rows}, {2})

    def test_window_independence(self):
        rng = np.random.default_rng(12)
        for fs, kind in [(1000, "ECG"), (64, "PPG"), (250, "RESP")]:
            x = rng.normal(size=120*fs)
            x[20*fs] = np.nan
            out = PendingWindows()
            waveform(out, "s", "t", x, fs, 2, 1, kind)
            counters = {}
            for (_, j, d, actual, _, _), kwargs in out.rows:
                k = counters.get((j, d), 0)
                counters[j, d] = k+1
                block = x[k*d*fs:(k+1)*d*fs]
                y = rate(block, fs, 25)[25:-25] if j == 2 else legacy_intervals(block, fs, kind, d)
                np.testing.assert_equal(actual, y)
                self.assertEqual(kwargs["probe"] is not None, d == 60 and k == 0)
        x = rng.normal(size=480)
        out = PendingWindows()
        eda(out, "s", "t", x, 4, 35)
        y = next(q[3] for q, _ in out.rows if q[1] == 37 and q[2] == 60)
        np.testing.assert_equal(y, filtered_eda(x[4:236]))

    def test_batch_equivalence(self):
        rng = np.random.default_rng(19)
        a = Collector(6, repeats=51)
        b = BatchedCollector(6, repeats=51)
        for n in (0, 2, 15, 31, 99, 100, 124, 202, 457, 770, 1025):
            x = rng.normal(size=n)
            if n % 2:
                x[::19] = np.nan
            for c in (a, b):
                c.add("s", 9, 60, x, bool(n % 2), variant=str(n))
        r = tensor(a.records())["records"]
        q = tensor(b.records())["records"]
        for p, t in zip(r, q, strict=True):
            for u, v in zip(p, t, strict=True):
                if isinstance(u, float):
                    self.assertTrue(math.isclose(u, v, rel_tol=0, abs_tol=1e-11))
                else:
                    self.assertEqual(u, v)


if __name__ == "__main__":
    unittest.main()
