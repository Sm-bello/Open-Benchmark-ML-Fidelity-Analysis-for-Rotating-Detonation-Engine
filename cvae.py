"""Small conditional VAE over trajectory identities, not physical fields.

q(z|x,y) is diagonal Gaussian; p(z|x) is standard normal. The Gaussian
observation model has fixed diagonal variance and an affine-normalized
mean. Return that mean for a prior draw (no observation noise). Negative
coefficients are possible: field sums stay in the training affine span but
need not be physically admissible. With one identity per condition, latent
variation is not calibrated uncertainty. Even the temporal model sees only
repeated identities, not measured dynamics, and may learn constant weights.
"""
import numpy as np


_FRAMES = 20
_LATENT = 3
_VARIANCE = 0.01
_SMOOTH = 1.0


def _init(n, temporal, rng):
    params = {}
    for name, inputs, outputs in [('enc', 3 + n, 2 * _LATENT),
                                  ('dec', 3 + _LATENT + (3 if temporal else 0), n)]:
        for layer, a, b in [('1', inputs, 24), ('2', 24, outputs)]:
            params[name + layer + 'w'] = rng.normal(0, np.sqrt(2 / (a + b)), (a, b))
            params[name + layer + 'b'] = np.zeros(b)
    return params


def _network(p, name, u):
    w1, b1, w2, b2 = (p[name + k] for k in ('1w', '1b', '2w', '2b'))
    h = np.tanh(u @ w1 + b1)

    def backward(dout, grads):
        grads[name + '2w'] = h.T @ dout
        grads[name + '2b'] = dout.sum(axis=0)
        dh = (dout @ w2.T) * (1 - h*h)
        grads[name + '1w'] = u.T @ dh
        grads[name + '1b'] = dh.sum(axis=0)
        return dh @ w1.T

    return h @ w2 + b2, backward


def _decode(p, x, z, temporal):
    u = np.column_stack((x, z))
    frames = _FRAMES if temporal else 1
    if temporal:
        t = np.linspace(-1, 1, frames)
        features = np.column_stack((t, np.sin(np.pi*t), np.cos(np.pi*t)))
        u = np.column_stack((u.repeat(frames, axis=0), np.tile(features, (len(x), 1))))
    raw, back = _network(p, 'dec', u)
    weights = raw + (1 - raw.sum(axis=1, keepdims=True)) / raw.shape[1]

    def backward(dw, grads):
        dw = dw.reshape(raw.shape)
        du = back(dw - dw.mean(axis=1, keepdims=True), grads)
        # One latent is shared across the entire sequence.
        return du.reshape(len(x), frames, -1)[:, :, 3:3 + _LATENT].sum(axis=1)

    return weights.reshape(len(x), frames, -1), backward


def _loss_grad(p, x, y, eps, temporal):
    """One reparameterized sample; average over examples, never identity axes.

    Scale negative ELBO by observation variance (omit constant). Average
    reconstruction over frames so repeating a label doesn't amplify it
    relative to the per-sequence KL. Penalize mean squared first differences.
    """
    stats, enc_back = _network(p, 'enc', np.column_stack((x, y)))
    mu, logvar = np.split(stats, 2, axis=1)
    noise = np.exp(0.5 * logvar) * eps
    w, dec_back = _decode(p, x, mu + noise, temporal)
    b, frames, _ = w.shape
    err = w - y[:, None, :]
    dw = err / (b * frames)
    loss = 0.5 * np.sum(err * dw)
    if temporal:
        diff = np.diff(w, axis=1)
        grad = _SMOOTH * diff / (b * (frames - 1))
        loss += 0.5 * np.sum(diff * grad)
        dw[:, 1:] += grad
        dw[:, :-1] -= grad

    k = _VARIANCE / b
    excess = np.expm1(logvar)
    loss += 0.5 * k * np.sum(mu*mu + excess - logvar)
    grads = {}
    dz = dec_back(dw, grads)
    dmu = dz + k * mu
    dlogvar = 0.5 * (dz * noise + k * excess)
    enc_back(np.column_stack((dmu, dlogvar)), grads)
    return loss, grads


def generate(x, query, seed, temporal=False, epochs=300):
    """Fit on standardized (n,3) conditions; return (m,20,n) affine weights.

    Query rows are already standardized by the caller. The seed controls
    initialization, full-batch Adam training, and independent prior draws.
    Static weights repeat exactly for all 20 frames.
    """
    x, query = np.asarray(x, dtype=float), np.asarray(query, dtype=float)
    for a in (x, query):
        if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all():
            raise ValueError('expected finite conditions with three columns')
    if not len(x) or epochs < 1:
        raise ValueError('need training rows and positive epochs')
    init, train, prior = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
    p = _init(len(x), temporal, init)
    y = np.eye(len(x))
    first = {key: np.zeros_like(v) for key, v in p.items()}
    second = {key: np.zeros_like(v) for key, v in p.items()}
    for step in range(1, epochs + 1):
        eps = train.standard_normal((len(x), _LATENT))
        _, grads = _loss_grad(p, x, y, eps, temporal)
        for key, g in grads.items():
            first[key] = 0.9 * first[key] + 0.1 * g
            second[key] = 0.999 * second[key] + 0.001 * g*g
            m = first[key] / (1 - 0.9**step)
            v = second[key] / (1 - 0.999**step)
            p[key] -= 0.01 * m / (np.sqrt(v) + 1e-8)
    if not len(query):
        return np.empty((0, _FRAMES, len(x)))
    z = prior.standard_normal((len(query), _LATENT))
    weights, _ = _decode(p, query, z, temporal)
    return weights if temporal else weights.repeat(_FRAMES, axis=1)
