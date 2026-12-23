"""NumPy CVAE checks; run via python -B -m unittest test_cvae."""
import unittest

import numpy as np

if __package__:
    from . import cvae
else:
    import cvae


class TestCVAE(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(44)
        self.x = self.rng.normal(size=(11, 3))
        self.query = self.rng.normal(size=(4, 3))

    def test_all_parameter_gradients(self):
        # Hold reparameterization noise fixed for both sides of each difference.
        x, y = self.x[:3], np.eye(3)
        eps = self.rng.normal(size=(3, cvae._LATENT))
        for temporal in (False, True):
            p = cvae._init(3, temporal, self.rng)
            args = (p, x, y, eps, temporal)
            _, grads = cvae._loss_grad(*args)
            for key, a in p.items():
                numeric = np.empty_like(a)
                for i in np.ndindex(a.shape):
                    original = a[i]
                    a[i] = original + 1e-5
                    plus = cvae._loss_grad(*args)[0]
                    a[i] = original - 1e-5
                    minus = cvae._loss_grad(*args)[0]
                    a[i] = original
                    numeric[i] = (plus - minus) / 2e-5
                np.testing.assert_allclose(grads[key], numeric, atol=2e-9, rtol=1e-5,
                                           err_msg=f'{temporal=} {key}')

    def test_duplicate_batch(self):
        eps = self.rng.normal(size=(11, cvae._LATENT))
        for temporal in (False, True):
            p = cvae._init(11, temporal, self.rng)
            batch = (self.x, np.eye(11), eps)
            loss, grad = cvae._loss_grad(p, *batch, temporal)
            twice = [a.repeat(2, axis=0) for a in batch]
            loss2, grad2 = cvae._loss_grad(p, *twice, temporal)
            self.assertAlmostEqual(loss, loss2)
            for key in p:
                np.testing.assert_allclose(grad[key], grad2[key], atol=1e-13)

    def test_generation(self):
        q = self.query.copy()
        q[1] = q[0]
        for temporal in (False, True):
            w = cvae.generate(self.x, q, 5, temporal)
            self.assertEqual(w.shape, (4, 20, 11))
            self.assertEqual(w.dtype.kind, 'f')
            self.assertTrue(np.isfinite(w).all())
            np.testing.assert_allclose(w.sum(axis=2), 1, atol=1e-13, rtol=0)
            self.assertEqual(bool(np.any(np.diff(w, axis=1))), temporal)
            self.assertFalse(np.allclose(w[0], w[1]))
            prefix = cvae.generate(self.x, q[:2], 5, temporal)
            np.testing.assert_allclose(w[:2], prefix, atol=1e-13)

    def test_shared_prior_draw(self):
        from unittest.mock import patch
        prior = np.random.default_rng(np.random.SeedSequence(7).spawn(3)[2])
        expected = prior.standard_normal((4, cvae._LATENT))
        with patch.object(cvae, '_decode', wraps=cvae._decode) as decode:
            cvae.generate(self.x, self.query, 7, temporal=True, epochs=2)
            _, query, z, _ = decode.call_args.args
            np.testing.assert_array_equal(query, self.query)
            np.testing.assert_array_equal(z, expected)


if __name__ == '__main__':
    unittest.main()
