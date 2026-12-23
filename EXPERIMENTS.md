# Reviewer protocol: conditional prediction of nonreacting fields

## Reproduction levels

1. From a clone run `python quickstart.py`. Alternatively use `python -m pip install -r requirements.txt`, `python -m unittest discover`, then `python replay.py`. The compact replay refits the models, then checks 264 rows × six RMSEs against [direct evaluation](reference_scores.csv) at relative tolerance 1e-5 and absolute tolerance 1e-9. No field download is needed. A passing replay verifies arithmetic and refitting, not CFD provenance.
2. With the canonical 12-case archive, run `python quickstart.py --trials /path/to/spatial_fields_fixed.npz --out rerun.csv`. Choose a fresh output path. This computes errors directly and counts invalid cell values. The archive SHA-256 is `f98fc5ef8ad53b8ac7731c38de66a00a23f66dd5181d9ccc4b4118bb6e15ae81`. Raw field availability is separate; the 72-case archive is not a substitute. To regenerate the compact inputs, run `python replay.py --export /path/to/spatial_fields_fixed.npz` in a copy without `inner_products.json`.
3. `python reacting_check.py /path/to/verification` requires the separate startup histories and metadata. `python -m unittest test_reacting_check` exercises the diagnostic with fixtures, not the private histories. No claim of independent reacting validation is made.

## Questions and results

Mean of per-case spatiotemporal RMSEs, averaging stochastic seeds equally. Species counts refer to individual H2 or O2 values outside [0,1] by more than 1e-10. Each deterministic method has 21,600,000 checks, each stochastic method 64,800,000. Reference fields: zero violations. These are not counts of unique affected cells.

| Trial | Question / method | p kPa | T K | Species violations |
|---|---|---:|---:|---:|
| E01 | What if conditions are ignored? Training mean |33.537|64.663|0|
| E02 | Is nearest-condition retrieval enough? |22.064|65.553|0|
| E03 | How far does linear regression get? |7.073|53.851|9,064|
| E04 | Does six-mode POD with ridge improve it? |7.017|52.944|7,424|
| E05 | Does a neural predictor improve on linear? |7.081|54.024|26,644|
| E06 | Can the conditional generator predict unseen cases? |12.442|63.629|84,689|
| E07 | Does a 1:1 synthetic mix help E05? |7.997|54.057|33,730|
| E08 | Does time conditioning improve E06? |12.538|62.396|103,638|
| E09 | Does projecting E06 onto convex weights preserve species bounds? |18.557|56.964|0|
| E07-bounded | Does using bounded training examples help E05? |8.109|52.539|26,991|

E07 improved pressure over E05 in only 1/12 conditions after seed averaging. Bounded mixing improved pressure in 3/12 and temperature in 6/12. Bounding the generator did not bound its downstream regressor. A lower mean on one channel does not imply a reliable advantage. Do not treat the 36 stochastic evaluations as independent physical experiments. These cases were previously inspected; this is cross-validation, not a prospective blind test.

**E10: Can the reacting data support a new-condition validation?** No. The archived off/on test showed reaction activation. Across 30 matched frames the largest differences in peak pressure and temperature relative to the smaller time step were 4.36% and 6.50%. The two trajectories share a condition. This is neither grid convergence nor evidence of stable rotating detonation. Independent reacting conditions, conservation and grid checks, and a predeclared acceptance criterion are required before engine accuracy claims.

## What is fitted

- Hold out all 20 frames of one condition at a time. Fit scaling, bases and models using the other 11. Inputs are equivalence ratio, initial pressure and initial temperature only. No CJ labels, historic synthetic rows, checkpoint selection or test-set tuning. Seeds 17, 43 and 101; seed 0 denotes deterministic methods.
- E05 is a single-hidden-layer random-feature network: 32 fixed tanh features and an unpenalized linear skip, with ridge-fitted output weights. This is not a deep image model. Each training case is represented by a unit vector; multiplying predicted coefficients by the training trajectories gives full fields.
- E06 is a new coefficient-space CVAE, **not** a retraining of the legacy image CVAE. The encoder sees the condition and training identity. The decoder uses condition and a three-dimensional latent. Adam runs 300 full-batch steps, learning rate 0.01. Held-out synthesis uses a prior draw only. E08 adds time features and a smoothness penalty, with a shared latent and repeated identity labels. This does not learn a time integrator. Variation between seeds is not calibrated predictive uncertainty.
- E07 adds 11 generated trajectories at cyclic adjacent training-condition midpoints. Same predictor and seeds as E05. E09 projects affine weights to a nonnegative unit simplex after generation; this preserves scalar bounds for bounded inputs, not mass, momentum, energy or reaction physics. E07-bounded uses that projection for augmentation, not prediction. The generator cannot represent fields outside the training span.
- For each time and channel the compact file stores G = Y Yᵀ, with one row of flattened field values per case in Y. Fitting uses only the training submatrix. After prediction the error vector r contains training coefficients and −1 for the test case. The squared residual sum is rᵀ G r. Divide its time sum by 20 × 150 × 300, take the square root, and convert pressure to kPa. This cannot recover pointwise violations or independently audit the simulation inputs. The compact and full paths share prediction code but differ in how errors are evaluated.
