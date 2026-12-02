# Lineshape-guided calibration selection for nitrogen-vacancy thermometry under varying laser and microwave powers

Tianyu Chu, Libin Huang (corresponding author), Liye Zhao and Yuhai Wang, Southeast University.

[Research manuscript (PDF)](manuscript/main.pdf) | [Supplementary material](manuscript/supplementary.pdf) | [LaTeX sources](manuscript/latex_source.zip) | [Chinese bilingual reader (download and open locally)](manuscript/reader-zh.html)

The temperature readout receives the ODMR spectrum without its excitation label. A frozen classifier selects the laser and microwave setting, and the corresponding calibration converts the fitted resonance centre to temperature. On the 110-record evaluation set the MAE relative to the copper-side PT100 is 0.644 degC for a common line, 0.406 degC for state offsets with a common slope, and 0.306 degC for state offsets and slopes. A neural temperature readout using the same predicted setting gives 0.307 degC.

Two evaluation spectra exactly match training inputs. Excluding them gives 0.638, 0.405, 0.304 and 0.305 degC, respectively. The supplementary material also reports tests on held-out repeats and held-out temperatures. All coefficients describe this mounted thermometer and its nine calibrated nominal settings.

## Reproduce the current results

Run the commands from the repository root. The frozen replay uses the packaged arrays and weights and performs no training.

~~~sh
python -m pip install -r manuscript/requirements.txt
python manuscript/code/reproduce.py
~~~

Per-record predictions and cohort metrics are written to [manuscript/verification](manuscript/verification). [Revised plots](manuscript/figures) can be regenerated with the Python plotting code. To rebuild the paper, unpack the [self-contained LaTeX archive](manuscript/latex_source.zip) or compile main.tex and supplementary.tex in [manuscript](manuscript) with Tectonic. The [HTML guide](manuscript/reader-zh.html) embeds both PDFs for offline reading.

The directories below preserve the earlier cascaded-network analysis. Its rounded global double-Lorentzian baseline uses the original fixed coefficients. The current comparison refits all three calibrations with the same 96 input files (95 distinct spectra).

## Original experiment and legacy evaluation

| Path | Contents |
|---|---|
| `scripts/` | Pipeline: joint 3x3 power-state calibration, ResNet-1D power classifier, dual-stream regressor, evaluation, Monte-Carlo, figure scripts |
| `figure_scripts/` | Graphical-abstract generator |
| `data/raw_spectra_seed104/` | 104 seed CW-ODMR spectra covering the 3x3 laser x microwave power-state matrix and 40-80 degC calibration range |
| `data/raw_spectra_validation110/` | 110-spectrum real-world validation set |
| `results/` | Per-group calibration (`fulldata_groups.json`), 110-spectrum evaluation, bootstrap/Monte-Carlo records, 9x9 confusion matrix, fits (JSON/CSV) |
| `models_weights/` | Trained network weights (`.pth`), calibrated per-state coefficients (`.npy`/CSV/JSON), and the aligned 50k synthetic training set |
| `environment/` | `requirements.txt` (Python >= 3.10; CPU inference is sufficient for all evaluation scripts) |

## Reproducing the original analysis

1. `pip install -r environment/requirements.txt`
2. Per-state calibration of the apparent temperature coefficient: scripts operating on `data/raw_spectra_seed104/` reproduce `results/fulldata_groups.json` (k_i range -86.9 to -96.0 kHz/K, mean -90.2, R2 0.9896-0.9994).
3. Evaluation on `data/raw_spectra_validation110/` reproduces the 0.31 degC temperature MAE of the proposed cascade (vs 2.18 / 0.64 degC for Single/Double-Lorentzian fitting) and the 9x9 confusion matrix (99.1% power-state classification accuracy).
