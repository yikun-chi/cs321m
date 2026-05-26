# CS321M

This repository contains the v1 implementation for the Predictive AI Evaluation
Challenge project.

## Contents

- `v1/`: PGE-Lite source code, runtime entrypoints, requirements, and validation
  metrics for the original v001 submission.

Generated artifacts such as `model.joblib`, `submission.zip`, cached datasets,
and Python bytecode are intentionally excluded. Rebuild the v1 artifact from the
project root with:

```powershell
python .\v1\prepare_data.py
python .\v1\train.py --split item --val-frac 0.2 --epochs 1
```
