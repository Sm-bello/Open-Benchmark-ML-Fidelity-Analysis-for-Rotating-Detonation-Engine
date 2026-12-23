# PHI-Twin-RDE | Field prediction benchmark

**Scope correction.** This is a software benchmark on 12 nonreacting OpenFOAM trajectories, not a validated rotating detonation dataset. Combustion was inactive in the original cases: water and heat release stayed zero. The 60 generated samples in the historical RDE-72 collection are not independent simulations and are excluded. Earlier neural speedup, engine performance and conference publication claims are withdrawn pending evidence.

## Reproduction

Use Python 3.12 with NumPy 2.4.6. Run from this repository's root:

```sh
python -B -m unittest discover -s CFD_Simulations -p 'test_benchmarks.py'
python -B reproduce.py spatial_fields_fixed.npz
```

The tests use small fixtures and need no external files. Full reproduction requires the exact 197,768,920-byte archive (SHA-256 checked by the runner), distributed separately from Git. Do not substitute the combined 72-row file. No Zenodo DOI has been assigned to this benchmark release.

## Protocol

Hold out one entire condition at a time (RDE_01 through RDE_12). Each trajectory contains 20 frames on a 150 by 300 grid. Predict all fields from equivalence ratio, initial pressure (Pa) and temperature (K); CJ labels are excluded. Condition scaling and POD fitting use only the other eleven cases. Native-unit POD can overweight pressure. RMSE is calculated over time and space per channel, then averaged equally across folds. Fold training sets overlap; these are not independent experimental replicates.

| Baseline | p (kPa) | T (K) | Ux (m/s) | Uy (m/s) | H2 mass fraction | O2 mass fraction |
|---|---:|---:|---:|---:|---:|---:|
| Training mean | 33.5374 | 64.6627 | 14.2288 | 9.64937 | .00675035 | .0158913 |
| Nearest | 22.0639 | 65.5526 | 13.9004 | 10.2421 | .00439574 | .0168719 |
| Linear | 7.07304 | 53.8511 | 12.0144 | 8.97550 | .00204755 | .0156981 |
| POD-6 + ridge | 7.01739 | 52.9438 | 11.8638 | 8.83622 | .00370872 | .0153373 |

POD reduces mean pressure RMSE by only 0.056 kPa relative to linear and increases hydrogen RMSE. This measures agreement with archived fields, not physical fidelity. No reacting holdout, validated wave speed, design loads or neural inference timing is claimed.
