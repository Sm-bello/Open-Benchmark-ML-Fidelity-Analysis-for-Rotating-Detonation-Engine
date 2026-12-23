"""Replay every RMSE from small case-by-case inner products, without cell data."""
import argparse
import csv
import json
from pathlib import Path
import trials as tr
import numpy as np

ROOT = Path(__file__).resolve().parent
STATS = ROOT / 'inner_products.json'


def export(path):
    tr.reproduce.verify(path)
    y, _, x, names = tr.load_dataset(path,12)
    blocks = np.empty((20,6,12,12))
    for t in range(20):
        for c in range(6):
            b = y[:,t,c].reshape(12,-1).astype(float)
            blocks[t,c] = b@b.T
    with STATS.open('x') as f:
        json.dump(dict(sha256=tr.reproduce.SHA, names=names.tolist(), x=x.tolist(), gram=blocks.tolist()),f)


def replay():
    meta = json.loads(STATS.read_text())
    x, g = np.asarray(meta['x']), np.asarray(meta['gram'])
    if meta['sha256'] != tr.reproduce.SHA or g.shape != (20,6,12,12) or len(np.unique(x,axis=0)) != 12:
        raise ValueError('Wrong archive or shape')
    scores = {}
    for k,name in enumerate(meta['names']):
        train = np.delete(np.arange(12), k)
        fit = g[:,:,train,:][:,:,:,train].sum(axis=(0,1))
        for seed in tr.SEEDS:
            w = tr.predict(x[train], x[k], fit, seed)
            # Coefficient of truth is -1, used only AFTER prediction.
            r = np.insert(w,k,-1.,axis=2)
            mse = np.einsum('mti,tcij,mtj->mc',r,g,r)/(20*150*300)
            if not np.isfinite(mse).all() or (mse<0).any():
                raise ValueError('Invalid quadratic error')
            for i,method in enumerate(tr.METHODS):
                scores[method,name,0 if i<4 else seed] = np.sqrt(mse[i])/tr.SCALE
    # Reference read only after all models have been fitted and scored.
    with (ROOT/'reference_scores.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(scores) or len(rows)!=264:
        raise ValueError('Unexpected score count')
    for row in rows:
        result = scores.pop((row['method'],row['holdout'],int(row['seed'])))
        np.testing.assert_allclose(result,[float(row[c]) for c in tr.CH],rtol=1e-5,atol=1e-9)
    print('Verified 264 rows x 6 channels against direct full-field RMSE. Cell bounds require the original archive.')
    print('method', *tr.CH)
    for method in tr.METHODS:
        print(method,np.mean([[float(r[c]) for c in tr.CH] for r in rows if r['method']==method],axis=0))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export',type=Path,help='Build statistics from canonical NPZ in a directory without inner_products.json')
    args = p.parse_args()
    if args.export:
        export(args.export)
    replay()
