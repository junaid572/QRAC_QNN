"""Numbers reported in the paper, from the stored runs and the data files.

  - validation accuracy at epoch 100 (mean +- sample s.d. over 20 runs) for every setting
  - QRAC vs basis encoding: paired t-test over runs (run k of every setting uses the same split)
  - composite task: sizes of the balanced image sets and of the balanced composite dataset
  - duplicates: distinct input patterns among the 600 selected samples, and the fraction of
    validation samples with an exact copy in the training set

usage: python analyze_results.py [results/runs] [data]
"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from qrac_data import SETTINGS, select_samples

runs = sys.argv[1] if len(sys.argv) > 1 else os.path.join('results', 'runs')
data = sys.argv[2] if len(sys.argv) > 2 else 'data'
SEEDS = range(1, 21)


def final(setting, col='val_accuracy'):
    return np.array([pd.read_csv(os.path.join(runs, setting, f'seed{k}', 'history.csv'))[col].iloc[-1]
                     for k in SEEDS])


print('Validation accuracy at epoch 100 (20 runs)')
for s in ['qrac_12', 'EC_12', 'qrac_9', 'EC_9', 'sum_12', 'sum_9']:
    v, t = final(s), final(s, 'accuracy')
    print(f'  {s:8s} {v.mean():.3f} +- {v.std(ddof=1):.3f}   (range {v.min():.3f}-{v.max():.3f}; '
          f'training accuracy {t.mean():.3f})')

print('\nQRAC vs basis encoding, paired t-test over runs')
for n in (12, 9):
    q, b = final(f'qrac_{n}'), final(f'EC_{n}')
    p = stats.ttest_rel(q, b).pvalue
    print(f'  {n} qubits: QRAC - basis = {q.mean() - b.mean():+.3f}, p = {p:.2g}, '
          f'QRAC better in {(q > b).sum()}/20 runs')

print('\nComposite task')
for n in (12, 9):
    d = np.load(os.path.join(data, SETTINGS[f'sum_{n}'][3][0]))
    per_class = min((d['labels'] == 0).sum(), (d['labels'] == 1).sum())
    sizes = []
    for k in SEEDS:
        np.random.seed(k)
        _, ys = select_samples(f'sum_{n}', data)
        sizes.append(len(ys) // 2)
    print(f'  {n} qubits: each image set {2 * per_class} images ({per_class} per class); '
          f'composite samples per class: {min(sizes)}-{max(sizes)}')

print('\nDuplicates among the 600 selected samples (binary classification)')
for name, f in [('36 pixels', 'reduced_dataset_36pixels_QRAC.npz'),
                ('27 pixels', 'reduced_dataset_27pixels_QRAC.npz'),
                ('12 pixels', 'reduced_dataset_12pixels_V2.npz'),
                ('9 pixels', 'reduced_dataset_9pixels_V2.npz')]:
    setting = {'36': 'qrac_12', '27': 'qrac_9', '12': 'EC_12', '9': 'EC_9'}[name.split()[0]]
    frac, distinct = [], None
    for k in SEEDS:
        np.random.seed(k)
        Xs, ys = select_samples(setting, data)
        Xs = Xs.reshape(len(Xs), -1)
        distinct = len(np.unique(Xs, axis=0))
        X_tr, X_va, _, _ = train_test_split(Xs, ys, test_size=0.2, shuffle=True, stratify=ys,
                                            random_state=42)
        train = {r.tobytes() for r in X_tr}
        frac.append(np.mean([r.tobytes() in train for r in X_va]))
    print(f'  {name:9s}: {distinct} distinct patterns; validation samples with a copy in the '
          f'training set: {100 * np.mean(frac):.0f}%')
