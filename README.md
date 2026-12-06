# Quantum Random Access Coded Quantum Neural Networks

Code and data for the paper *Quantum Random Access Coded Quantum Neural Networks*
(J. ur Rehman). This folder contains everything needed to rebuild the datasets, train all
networks, and reproduce the reported numbers and the training-curve figures.

## Contents

| Path | What it is |
|---|---|
| `data/mnist_train.npz` | MNIST training set (60,000 images, labels), the input of `prepare_data.py` |
| `data/reduced_dataset_*.npz` | Processed datasets used in the paper (output of `prepare_data.py`) |
| `prepare_data.py` | MNIST → binarized digits 0/1 → pixel importance score → 36/27/12/9-pixel datasets |
| `qrac_data.py` | The six settings of the paper and the selection of the samples of one run |
| `qrac_qnn.py` | GPU state-vector simulator (PyTorch) and training of one network |
| `run_all.sh` | Trains all six settings × 20 runs |
| `aggregate.py` | Per-epoch mean and s.d. over the 20 runs (the data of the training-curve figures) |
| `analyze_results.py` | Accuracies, paired *t*-tests, composite-task dataset sizes, duplicate statistics |
| `classical_baselines.py` | Logistic regression and a 10-unit network on the same 20 splits |
| `figures/*.tex` | pgfplots sources of the training-curve figures (read `results/aggregated`) |
| `results/runs/<setting>/seed<k>/` | `history.csv` (per-epoch loss/accuracy) and `summary.json` of the 120 runs in the paper |
| `results/aggregated/` | Output of `aggregate.py` |
| `results/paper_numbers.txt` | Output of `analyze_results.py` |
| `results/classical_baselines.{txt,csv}` | Output of `classical_baselines.py` |

## Settings

| Setting | Task | Encoding | Qubits | Data file(s) |
|---|---|---|---|---|
| `qrac_12` | digits 0 vs 1 | QRAC, 3 pixels per qubit | 12 | `36pixels_QRAC` |
| `EC_12` | digits 0 vs 1 | basis, 1 pixel per qubit | 12 | `12pixels_V2` |
| `qrac_9` | digits 0 vs 1 | QRAC, 3 pixels per qubit | 9 | `27pixels_QRAC` |
| `EC_9` | digits 0 vs 1 | basis, 1 pixel per qubit | 9 | `9pixels_V2` |
| `sum_12` | do three digits sum to 2? | QRAC, pixel *i* of three images on qubit *i* | 12 | `12pixels_V1/V2/V3` |
| `sum_9` | do three digits sum to 2? | QRAC, pixel *i* of three images on qubit *i* | 9 | `9pixels_V1/V2/V3` |

Model: encoded product state → 4 × (R<sub>X</sub> R<sub>Y</sub> R<sub>Z</sub> on every qubit + ring of CNOTs)
→ R<sub>X</sub> R<sub>Y</sub> R<sub>Z</sub> → ⟨Z<sub>i</sub>⟩ on every qubit, each estimated from 1,000 shots →
Dense(10, ReLU) → Dense(1). 321 (12 qubits) and 246 (9 qubits) trainable parameters.
Gradients of the circuit parameters by the parameter-shift rule, with every shifted expectation
also estimated from 1,000 shots. Binary cross-entropy, Adam (learning rate 0.05), batch size 200,
100 epochs, no early stopping. Binary classification uses the first 300 samples of each class
(480 training / 120 validation samples, stratified split); run *k* (seed *k*) of every setting
uses the same split, so settings are compared with paired *t*-tests.

## Reproducing the results

```bash
pip install -r requirements.txt

# 1. Datasets (optional: data/ already holds the output; the arrays come out identical)
python prepare_data.py --out data_new

# 2. Train all 120 networks (GPU, one run at a time; finished runs are skipped)
bash run_all.sh python results/runs_new

# 3. Statistics and baselines (CPU, about a minute)
python analyze_results.py results/runs_new
python classical_baselines.py data results/runs_new results/classical_baselines_new.csv

# 4. Figures: aggregate.py overwrites results/aggregated, which the figure sources read
python aggregate.py results/runs_new results/aggregated
cd figures && for f in *.tex; do pdflatex "$f"; done
```

Without arguments, the scripts of steps 3 and 4 use the stored runs (`results/runs`), so the
numbers and figures in the paper can be checked without a GPU.

**Run time.** A 12-qubit run takes about 15–22 minutes on an RTX 5070 Ti or RTX 5080 (16 GB)
and 7–8 minutes on an L40S; a 9-qubit run takes about 2 minutes (under 1 minute on an L40S).
All 120 runs take about 20 GPU-hours on a 16 GB card. If the GPU runs out of memory, lower
`--chunk` (the number of shifted circuits simulated at once) in `run_all.sh`.

**Exactness.** The data selection, the train/validation split and the initial parameters are
fixed by the seed. The 1,000-shot measurement samples are drawn on the GPU, and the random
numbers drawn depend on the GPU model and on `--chunk`. On the GPU model and with the
`--chunk` of a stored run, `qrac_qnn.py` reproduces that run exactly. The stored runs used
`--chunk 32768` on the RTX 5070 Ti and RTX 5080 and `--chunk 65536` on the L40S; `summary.json`
records the GPU of each run. On other hardware, individual runs differ slightly but the results
agree statistically: repeating all 20 `qrac_9` runs on one RTX 5070 Ti (16 of them were
originally trained on other GPUs) gave 0.924 ± 0.029, against 0.920 ± 0.027 for the stored runs
(paired *t*-test p = 0.41).

## Data preparation

`prepare_data.py` rebuilds the files in `data/` from `data/mnist_train.npz` (the arrays are
identical to those in `data/`):

1. Pixel values / 255 are binarized with threshold 0.05; digits 0 and 1 are kept (12,665 images,
   12,647 distinct).
2. Pixel importance score *s<sub>j</sub>* = Var<sub>c</sub>(μ<sub>cj</sub>) / (mean<sub>c</sub> Var(*x<sub>j</sub>* | *c*) + 10<sup>−8</sup>);
   the 36 highest-scoring pixels are kept and duplicate samples are deleted (2,712 samples:
   2,375 of digit 0 and 337 of digit 1). Three of these 36-pixel patterns occur in both classes;
   their labels in the processed files are fixed in `CONFLICT_LABELS` in the script.
3. QRAC files: pixels sorted by score and grouped in triples so that each qubit gets one high-,
   one medium- and one low-score pixel (36 pixels for 12 qubits, 27 pixels for 9 qubits).
4. 12- and 9-pixel files: the highest-scoring pixels in three column orders (V1, V2, V3); the
   basis-encoded networks use V2, the composite task uses one image from each of V1, V2 and V3.

All processed files keep the same sample order.

## Data source

MNIST: Y. LeCun, C. Cortes and C. J. C. Burges, *The MNIST database of handwritten digits*.
`data/mnist_train.npz` is the training split of the MNIST file distributed with Keras
(`https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz`).
