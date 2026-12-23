import unittest
from unittest.mock import patch
import numpy as np
import trials


class ProtocolTests(unittest.TestCase):
    def test_simplex(self):
        a = np.array([[-2.,1.,2.],[.2,.5,.3]])
        np.testing.assert_allclose(trials.simplex(a),[[0,0,1],[.2,.5,.3]])

    def test_training_only(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(11,3))
        q = rng.normal(size=3)
        calls = []
        def generator(z, query, seed, temporal=False):
            np.testing.assert_allclose(z,(x-x.mean(0))/x.std(0))
            calls.append(query.copy())
            return np.ones((len(query),20,11))/11
        with patch.object(trials,'generate',generator):
            w = trials.predict(x,q,np.eye(11),17)
        np.testing.assert_allclose(w.sum(-1),1.,atol=1e-9)
        self.assertEqual(w.shape,(10,20,11))
        self.assertEqual([len(v) for v in calls],[12,1])
        self.assertFalse(np.any(np.all(np.isclose(calls[0][:-1],calls[1]),axis=1)))
        self.assertFalse(np.allclose(w[4],w[6]))

    def test_exact_linear_skip(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(11,3))
        q = rng.normal(size=(1,3))
        np.testing.assert_allclose(trials.neural(x,x,q,43),q[0],atol=1e-10)
