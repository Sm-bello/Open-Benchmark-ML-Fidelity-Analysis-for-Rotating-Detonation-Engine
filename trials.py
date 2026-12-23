"""Fixed-protocol CPU trials. Never fit on a held-out trajectory."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import csv
from pathlib import Path
import numpy as np
import reproduce
from rde_benchmarks import CH, SCALE, load_dataset, fold_weights
from cvae import generate

SEEDS = (17, 43, 101)


def simplex(a):
    u = np.sort(a, axis=-1)[..., ::-1]
    offsets = (u.cumsum(-1)-1)/np.arange(1, a.shape[-1]+1)
    return np.maximum(a-offsets.max(axis=-1, keepdims=True), 0)


def neural(x, targets, q, seed):
    # Single hidden layer random-feature network with unpenalized linear skip.
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(3, 32))/np.sqrt(3)
    bias = rng.normal(size=32)
    def features(z):
        return np.c_[np.ones(len(z)), z, np.tanh(z@W+bias)/np.sqrt(32)]
    f = features(x)
    penalty = np.diag([0.]*4 + [1.]*32)
    return (features(q)@np.linalg.solve(f.T@f+penalty, f.T)@targets)[0]


def predict(x, q, gram, seed):
    n = len(x)
    z = (x-x.mean(0))/x.std(0)
    query = (q[None]-x.mean(0))/x.std(0)
    aug = (z+np.roll(z, 1, axis=0))/2
    if np.any(np.all(np.isclose(aug, query), axis=1)):
        raise ValueError('Synthetic query overlaps test condition')
    samples = generate(z, np.vstack([aug, query]), seed)
    temporal = generate(z, query, seed, temporal=True)[0]
    eye = np.eye(n)
    base = fold_weights(x, q, gram)
    mixed = np.vstack([eye, samples[:-1].mean(1)])
    rows = [*base, neural(z, eye, query, seed), samples[-1],
            neural(np.vstack([z, aug]), mixed, query, seed), temporal,
            simplex(samples[-1]),
            neural(np.vstack([z, aug]), np.vstack([eye, simplex(samples[:-1]).mean(1)]), query, seed)]
    return np.stack([np.broadcast_to(a, (20, n)) for a in rows])


METHODS = ['E01','E02','E03','E04','E05','E06','E07','E08','E09','E07-bounded']


def run(path, output):
    reproduce.verify(path)
    fields, real, x, names = load_dataset(path, 12)
    if fields.shape != (12,20,6,150,300) or not np.isfinite(fields).all():
        raise ValueError('Unexpected field data')
    n, nt, nc, ny, nx = fields.shape
    gram = np.zeros((n,n))
    for t in range(nt):
        y = fields[:,t].reshape(n,-1).astype(float)
        gram += y@y.T
    rows, weights = [], []
    for k in range(n):
        train = np.delete(np.arange(n), k)
        for seed in SEEDS:
            local = predict(x[train], x[k], gram[np.ix_(train,train)], seed)
            for method, w in zip(METHODS, local, strict=True):
                if seed != SEEDS[0] and method in METHODS[:4]:
                    continue
                rows.append((method,str(names[k]),seed if method not in METHODS[:4] else 0,k))
                weights.append(np.insert(w,k,0.,axis=1))
        print('Fitted',names[k],flush=True)
    weights = np.stack(weights)
    ids = np.array([row[-1] for row in rows])
    if not np.isfinite(weights).all() or np.any(weights[np.arange(len(rows)),:,ids]):
        raise ValueError('Nonfinite prediction or leakage')
    errors = np.zeros((len(rows),nc))
    bad = np.zeros(len(rows),dtype=np.int64)
    reference_bad = 0
    for t in range(nt):
        for c in range(nc):
            block = fields[:,t,c].reshape(n,-1).astype(float)
            # Direct residuals in chunks, including full resolution species checks.
            for start in range(0,len(rows),32):
                sl = slice(start,start+32)
                est = weights[sl,t]@block
                if c >= 4:
                    bad[sl] += ((est < -1e-10)|(est > 1+1e-10)).sum(1)
                est -= block[ids[sl]]
                errors[sl,c] += np.einsum('ij,ij->i',est,est)
            if c >= 4:
                reference_bad += np.count_nonzero((block < -1e-10)|(block > 1+1e-10))
    scores = np.sqrt(errors/(nt*ny*nx))/SCALE
    print('Reference species violations:',reference_bad)
    if not np.isfinite(scores).all():
        raise ValueError('Invalid scores')
    with output.open('x',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['method','holdout','seed',*CH,'out_of_bounds_species_values'])
        for row, result, count in zip(rows,scores,bad,strict=True):
            writer.writerow([*row[:3],*['%.10g'%v for v in result],count])
    for method in METHODS:
        mask = np.array([r[0]==method for r in rows])
        print(method, scores[mask].mean(0), 'violations',bad[mask].sum())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path,nargs='?',default=Path(reproduce.NAME))
    p.add_argument('--out',type=Path,default=Path('trial_scores.csv'))
    a = p.parse_args()
    if a.out.exists():
        p.error('Choose a new --out filename')
    if not a.archive.exists() and a.archive == Path(reproduce.NAME):
        reproduce.download(a.archive)
    run(a.archive,a.out)
