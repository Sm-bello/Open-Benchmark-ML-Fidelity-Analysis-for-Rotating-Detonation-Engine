#!/usr/bin/env python3
"""Leave one real CFD case (all frames) out; compare four field baselines.

python CFD_Simulations/rde_benchmarks.py dataset.npz
python CFD_Simulations/rde_benchmarks.py CFD_Simulations/spatial_fields_fixed.npz --real-only 12

Fields: (case,time,channel,y,x), pressure in Pa. Conditions: phi,p0,T0;
additional columns such as CJ are ignored. POD uses the raw joint trajectory
in native units (thus pressure can dominate), at most six modes per fold.
"""
import argparse
import json

import numpy as np

CH = ['p [kPa]', 'T [K]', 'Ux [m/s]', 'Uy [m/s]', 'Y_H2', 'Y_O2']
SCALE = np.array([1e3, 1., 1., 1., 1., 1.])
METHODS = ('mean of remaining cases', 'nearest case', 'per-pixel linear', 'POD-6 + ridge')


def load_dataset(path, real_only=None):
    with np.load(path, allow_pickle=False) as data:
        if 'conditions' in data:
            conditions = data['conditions']
            names = data['names'] if 'names' in data else np.arange(len(conditions))
        else:
            # spatial_fields_fixed.npz stores row-aligned metadata as JSON, not pickle.
            rows = json.loads(data['params'].item())
            conditions = np.array([[r['phi'], r['p0_pa'], r['T0_k']] for r in rows])
            names = np.array([r['case_id'] for r in rows])
        n = len(conditions)
        if conditions.ndim != 2 or conditions.shape[1] < 3 or names.shape != (n,):
            raise ValueError('expected conditions (N,>=3) and names (N,)')
        if 'is_synthetic' in data:
            mask = data['is_synthetic']
            if mask.shape != (n,) or not np.isin(mask, [0, 1]).all():
                raise ValueError('invalid is_synthetic mask')
            real = np.flatnonzero(mask == 0)
            if real_only is not None and len(real) != real_only:
                raise ValueError('--real-only conflicts with is_synthetic')
        elif real_only is not None and 0 <= real_only <= n:
            real = np.arange(real_only)
        else:
            raise ValueError('missing is_synthetic: verify provenance before using --real-only N')
        if len(real) < 2 or len(np.unique(names[real])) != len(real):
            raise ValueError('need at least two real cases with unique names')
        x = conditions[real, :3].astype(float)
        if not np.isfinite(x).all():
            raise ValueError('nonfinite real conditions')
        if len(np.unique(x,axis=0)) != len(x):
            raise ValueError('Repeated operating conditions: group replicas and time-step controls before cross-validation')
        if 'channels' in data and list(data['channels']) != ['p','T','Ux','Uy','H2','O2']:
            raise ValueError('unexpected channel order')
        if 'condition_names' in data and list(data['condition_names'][:3]) != ['phi','p0','T0']:
            raise ValueError('unexpected operating-condition order')
        fields = data['fields']
        if (fields.ndim != 5 or fields.shape[0] != n or fields.shape[2] != len(CH)
                or 0 in fields.shape):
            raise ValueError('expected nonempty fields (N,T,6,H,W)')
        if 'times' in data:
            times = data['times']
            if times.shape == fields.shape[:2]:
                times = times[real]
            elif times.shape == (fields.shape[1],):
                times = times[None, :]
            else:
                raise ValueError('expected times (T,) or (N,T)')
            if (not np.isfinite(times).all() or not (np.diff(times, axis=1) > 0).all()
                    or not np.allclose(times, times[0], atol=0, rtol=1e-7)):
                raise ValueError('real cases require matching, increasing frame times')
        else:
            print('No times: assuming frames align by index.')
    return fields, real, x, names[real]


def fold_weights(x_train, x_test, gram, nmodes=6, ridge=1e-3):
    """Each prediction is a weighted sum of training trajectories only."""
    n = len(x_train)
    mu, std = x_train.mean(0), x_train.std(0)
    scale = np.where(std > 0, std, 1.)
    z, query = (x_train - mu) / scale, (x_test - mu) / scale
    mean = np.full(n, 1. / n)
    nearest = np.zeros(n)
    nearest[np.argmin(np.sum((z - query)**2, axis=1))] = 1.
    design = np.column_stack((np.ones(n), z))
    test = np.r_[1., query]
    linear = test @ np.linalg.pinv(design)

    # For centered training fields HY = U S V', projection HY V_m V_m'
    # equals U_m U_m' HY. Never build spatial modes or per-pixel coefficients.
    h = np.eye(n) - mean
    _, u = np.linalg.eigh(h @ gram @ h)
    modes = u[:, -min(nmodes, n - 1):] if n > 1 else u[:, :0]
    reg = design.T @ design + ridge * np.eye(design.shape[1])
    pod = mean + test @ np.linalg.solve(reg, design.T @ modes) @ modes.T @ h
    return np.stack((mean, nearest, linear, pod))


def benchmark(fields, real, x):
    """Return RMSE (fold,method,channel), in native units."""
    n = len(real)
    _, nt, nc, ny, nx = fields.shape

    def blocks():
        for t in range(nt):
            for c in range(nc):
                yield c, fields[real, t, c].reshape(n, -1).astype(float, copy=False)

    # Cache only raw pairwise products. Subset BEFORE any centering or fitting.
    gram = np.zeros((n, n))
    for _, block in blocks():
        if not np.isfinite(block).all():
            raise ValueError('nonfinite real fields')
        gram += block @ block.T
    weights = np.zeros((n, len(METHODS), n))
    for k in range(n):
        train = np.flatnonzero(np.arange(n) != k)
        weights[k][:, train] = fold_weights(x[train], x[k], gram[np.ix_(train, train)])

    # Compute residuals directly, avoiding cancellation for nearly exact fits.
    errors = np.zeros((n, len(METHODS), nc))
    for c, block in blocks():
        residual = weights @ block - block[:, None, :]
        errors[:, :, c] += np.einsum('ijk,ijk->ij', residual, residual)
    return np.sqrt(errors / (nt * ny * nx))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path')
    parser.add_argument('--real-only', type=int, metavar='N', help='For unmasked legacy data, certify first N rows real; with mask check count only')
    args = parser.parse_args(argv)
    report(args.path, args.real_only)


def report(path, real_only=None):
    fields, real, x, names = load_dataset(path, real_only)
    print(f'{path}: {len(real)}/{len(fields)} real; fields {fields.shape}; inputs phi,p0,T0 (no CJ)')
    scores = benchmark(fields, real, x) / SCALE
    print('Leave-one-case-out RMSE')
    print(f'{"fold":16} {"method":25}' + ''.join(f'{c:>13}' for c in CH))
    for name, rows in zip([*names, 'mean over folds'], [*scores, scores.mean(axis=0)]):
        for method, row in zip(METHODS, rows):
            print(f'{str(name):16} {method:25}' + ''.join(f'{v:13.6g}' for v in row))


if __name__ == '__main__':
    main()
