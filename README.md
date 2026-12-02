# NV-center thermometry: data and code

This repository contains measured ODMR spectra, calibration and evaluation data, analysis code, trained network weights, and reproduction results for a study of NV-center temperature measurement under varying laser and microwave powers.

The repository contains data and code only; no manuscript PDF, supplementary document, or LaTeX source is hosted here.

## Repository contents

| Path | Contents |
|---|---|
| `data/raw_spectra_seed104/` | 104 seed CW-ODMR spectra covering the 3x3 laser x microwave power-state matrix and 40-80 degC calibration range |
| `data/raw_spectra_validation110/` | 110-spectrum evaluation set |
| `scripts/` | Calibration, power-state classification, regressors, evaluation, Monte-Carlo, and figure scripts |
| `figure_scripts/` | Graphical-abstract generator |
| `results/` | Per-setting calibration, 110-spectrum evaluation, bootstrap/Monte-Carlo records, confusion matrix, and fits |
| `models_weights/` | Trained network weights, calibrated per-setting coefficients, and aligned synthetic training data |
| `environment/requirements.txt` | Python dependencies (Python >= 3.10; CPU inference is sufficient for evaluation) |
| `manuscript/data/` | Packaged evaluation/calibration arrays, selected predictions, and model weights |
| `manuscript/code/` | Frozen replay code (`reproduce.py`, `networks.py`) |
| `manuscript/verification/` | Replay predictions and summary |
| `legacy/` | Archived earlier code, models, and figures |

## Reproduce the frozen evaluation

Run from the repository root:

```sh
python -m pip install -r environment/requirements.txt
python manuscript/code/reproduce.py
```

The replay script writes its predictions and summary under `manuscript/verification/`.

## Original experiment

- Nine nominal power settings: three laser levels (20%, 50%, 100%) x three microwave powers (-5, 0, +5 dBm).
- Calibration range: 40-80 degC.
- The packaged data and weights describe this mounted thermometer and its nine calibrated nominal settings.
