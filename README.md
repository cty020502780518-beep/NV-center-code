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

## Reproduce the 100-spectrum comparison / 100 条评价谱复算

Run from the repository root with Python and NumPy. This command uses the
[stored predictions](manuscript/verification/reproduced_predictions.csv) and
the measured spectra. No training or model loading is required.

```sh
python -m pip install numpy
python manuscript/code/reproduce_100.py
```

中文稿的两张结果表采用同一组 100 条评价谱。将 110 条存档谱与 103 条不同的原始谱逐点比对，
仅当 200 个频点的频率、对比度和误差三列全部相同时才判为重复。剔除 10 条匹配记录，
其中 2 条与训练模板相同。筛选过程不使用测温误差或分类结果。按记录工况分组统计，
温度预测仍使用原模型的工况识别结果。

The `paired100` subset excludes 10 of the 110 archived records that exactly
match one of the 103 distinct original spectra. All 200 values in each of the
frequency, contrast and error-bar columns must match. Two of these records
match training templates. The same selection applies to all five methods.
This is an exact-match screen only. It cannot establish acquisition independence.

| Method | MAE (°C) | RMSE (°C) | P95 (°C) |
|---|---:|---:|---:|
| Common calibration / 统一标定 | 0.593 | 0.725 | 1.321 |
| Offset correction / 偏移补偿 | 0.362 | 0.460 | 0.853 |
| Offset and slope correction / 联合补偿 | 0.261 | 0.305 | 0.502 |
| Direct regression / 直接回归 | 0.355 | 0.497 | 1.070 |
| Cascaded regression / 级联回归 | 0.262 | 0.304 | 0.527 |

MAE fell by **55.9%** for joint correction relative to common calibration
and by **26.2%** for cascaded relative to direct regression. Percent changes
use unrounded errors. P95 is the 95th percentile of absolute error.

- [Table 1 / 表 1](manuscript/verification/paired100/table1.csv) groups MAE by the recorded laser and microwave settings. The total weights each spectrum equally.
- [Table 2 / 表 2](manuscript/verification/paired100/table2.csv) reports all five methods in the order shown above.
- [Membership / 逐条筛选记录](manuscript/verification/paired100/membership.csv) lists all 110 zero-based sample IDs. The matched index refers to `original_pool.npz`.
- [Counts and reductions / 计数与降幅](manuscript/verification/paired100/counts.json) includes setting identification (109/110 before screening and 100/100 after), paired changes and counts at the 0.6 °C threshold.

Use `--out <directory>` to write the four files elsewhere. The existing
[summary](manuscript/verification/reproduced_summary.csv) also lists the full
110 records, the 108 that exclude only training matches and the 107 that
exclude the three previously flagged records. These filters are applied
separately to the same archive.

## Reproduce the frozen evaluation from weights

Run from the repository root:

```sh
python -m pip install -r environment/requirements.txt
python manuscript/code/reproduce.py
```

The replay script refits centers using the stored frequency column of each
spectrum, runs frozen inference and writes the predictions and summary to
`manuscript/verification/`. It also generates the same `paired100` report
from the new predictions. The recorded power labels are used for evaluation.

## Original experiment

- Nine nominal power settings: three laser levels (20%, 50%, 100%) x three microwave powers (-5, 0, +5 dBm).
- Calibration range: 40-80 degC.
- The packaged data and weights describe this mounted thermometer and its nine calibrated nominal settings.
