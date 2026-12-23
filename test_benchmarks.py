"""Run from root: python -m unittest CFD_Simulations.test_benchmarks"""
import contextlib
import io
import json
import unittest

import numpy as np

if __package__:
    from . import rde_benchmarks as bench
else:
    import rde_benchmarks as bench


def archive(**kwargs):
    stream = io.BytesIO()
    np.savez(stream, **kwargs)
    stream.seek(0)
    return stream


class TestBenchmarks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(428)
        self.data = dict(fields=rng.normal(size=(12, 2, 6, 3, 4)),
                         conditions=rng.normal(size=(12, 4)), names=np.arange(12),
                         times=np.tile([1., 2.], (12, 1)), is_synthetic=np.arange(12) % 5 == 0)

    def test_all_folds_against_dense_training_only_reference(self):
        self.data['conditions'][2, :3] *= 50
        for key in ('fields', 'conditions', 'times'):
            self.data[key][self.data['is_synthetic']] = np.nan
        self.data['conditions'][:, 3] = np.nan
        f, real, x, names = bench.load_dataset(archive(**self.data))
        np.testing.assert_array_equal(names, [1, 2, 3, 4, 6, 7, 8, 9, 11])
        self.assertEqual(x.shape, (9, 3))
        result = bench.benchmark(f, real, x)
        self.assertEqual(result.shape, (9, 4, 6))
        for k, held in enumerate(real):
            train = real != held
            z = (x - x[train].mean(0)) / x[train].std(0)
            a = np.c_[np.ones(len(x)), z]
            y = f[real[train]].reshape(sum(train), -1)
            avg = y.mean(0)
            nearest = y[np.linalg.norm(z[train] - z[k], axis=1).argmin()]
            linear = a[k] @ np.linalg.lstsq(a[train], y, rcond=None)[0]
            v = np.linalg.svd(y - avg, full_matrices=False)[2][:6]
            w = np.linalg.solve(a[train].T @ a[train] + 1e-3 * np.eye(4),
                                a[train].T @ (y - avg) @ v.T)
            preds = np.stack([avg, nearest, linear, avg + a[k] @ w @ v])
            err = preds.reshape((4,) + f[held].shape) - f[held]
            expected = np.sqrt(np.mean(err**2, axis=(1, 3, 4)))
            np.testing.assert_allclose(result[k], expected, atol=1e-10, rtol=1e-10)

    def test_reject_repeat_conditions(self):
        self.data['conditions'][1,:3] = self.data['conditions'][2,:3]
        with self.assertRaisesRegex(ValueError, 'Repeated operating conditions'):
            bench.load_dataset(archive(**self.data))

    def test_legacy_explicit_real_count_and_output(self):
        rows = [dict(case_id=name, phi=1, p0_pa=1e5, T0_k=temp) for name,temp in [('A',300),('B',310)]]
        f = np.zeros((2, 1, 6, 1, 1))
        f[1, 0, :, 0, 0] = [1000, 2, 3, 4, .5, .6]
        legacy = dict(fields=f, params=json.dumps(rows), times=[1.])
        with self.assertRaisesRegex(ValueError, 'is_synthetic'):
            bench.load_dataset(archive(**legacy))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            bench.report(archive(**legacy), 2)
        lines = out.getvalue().splitlines()
        for method in bench.METHODS:
            matches = [line for line in lines if method in line]
            self.assertEqual(len(matches), 3)
            for line in matches:
                self.assertEqual(line.split()[-6:], ['1', '2', '3', '4', '0.5', '0.6'])

    def test_metadata_checks(self):
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            bench.load_dataset(archive(**self.data), 12)
        self.data['times'][1, 1] += .01
        with self.assertRaisesRegex(ValueError, 'times'):
            bench.load_dataset(archive(**self.data))


if __name__ == '__main__':
    unittest.main()
