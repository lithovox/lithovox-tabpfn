# Upstream provenance: TabPFN for subsurface schematisation

## Reference repository

- URL: <https://github.com/tigtie09/tabpfn-for-subsurface-schematisation>
- Pinned commit: `244ebe3ecd55b2a5010a20770c38d741f9ad276e` (`244ebe3`)
- Code licence: MIT (`LICENSE`)
- Third-party model/weight terms: `THIRD_PARTY.md`

## Licence notice

The upstream experiment scripts are MIT-licensed, but **TabPFN-3 model weights and their outputs**
are governed by Prior Labs' **TabPFN-3 Non-Commercial License v1.0**
(<https://huggingface.co/Prior-Labs/tabpfn_3>). Those terms cover fine-tuned derivatives and
generated predictions/scores.

Accordingly, `lithovox-tabpfn` is strictly a **standalone, non-commercial research comparison
tool**:

- No TabPFN code, weights, or generated outputs are included in `lithovox-app` or its releases.
- Model weights are downloaded on demand into the local user cache on the evaluation machine and
  excluded by `.gitignore`.
- Every run requires `TABPFN_NONCOMMERCIAL_ACK=1`.

## Methodological relationship to upstream

- Upstream (`tigtie09/tabpfn-for-subsurface-schematisation`) predicts continuous CPT `Ic` on fixed
  `32 x 512` synthetic grids with `TabPFNRegressor` (`n_estimators=8`, `random_state=0`, six CPTs
  per section).
- `lithovox-app` models categorical soil classes on arbitrary 2D reference-line grids (`dx`, `dz`)
  via anisotropic 2D indicator kriging (plain and `follow_layers` DTW layer alignment).
- `lithovox-tabpfn` consumes portable bundles (`case.json` + `rust_kriging.zip`) exported directly
  by `lithovox-app` and evaluates `TabPFNClassifier` (`(chainage, level) -> soil`) in sliding
  6-profile windows against `lithovox-app`'s precomputed Rust 2D kriging folds on identical grids.
