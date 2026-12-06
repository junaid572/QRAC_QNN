"""Classical baselines on exactly the same 20 data splits as the QNN runs.

Inputs for an n-qubit comparison (n = 12, 9):
  majority : each QRAC triple (the three pixels on one qubit) compressed to one bit by
             majority vote, the classical counterpart of the 3->1 QRAC (n bits)
  basis    : the n pixels given to the basis-encoded QNN (n bits)
  all      : all 3n pixels that the QRAC-encoded QNN encodes
Models: logistic regression, and a network with one hidden layer of 10 ReLU units (the
classical head of the QNN) trained with the QNN settings: Adam, learning rate 0.05,
batch size 200, 100 epochs.

usage: python classical_baselines.py [data] [results/runs] [results/classical_baselines.csv]
"""
import os, sys, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
from qrac_data import select_samples
warnings.filterwarnings('ignore', category=ConvergenceWarning)

data = sys.argv[1] if len(sys.argv) > 1 else 'data'
runs = sys.argv[2] if len(sys.argv) > 2 else os.path.join('results', 'runs')
out = sys.argv[3] if len(sys.argv) > 3 else os.path.join('results', 'classical_baselines.csv')


def split(setting, seed):
    np.random.seed(seed)                               # as in qrac_qnn.py
    X, y = select_samples(setting, data)
    X = X.reshape(len(X), -1).astype(float)
    return train_test_split(X, y, test_size=0.2, shuffle=True, stratify=y, random_state=42)


def qnn_acc(setting, seed):
    return pd.read_csv(os.path.join(runs, setting, f'seed{seed}', 'history.csv')).val_accuracy.iloc[-1]


rows = []
for n in (12, 9):
    for seed in range(1, 21):
        Xq_tr, Xq_va, y_tr, y_va = split(f'qrac_{n}', seed)
        Xb_tr, Xb_va, yb_tr, yb_va = split(f'EC_{n}', seed)
        assert (y_tr == yb_tr).all() and (y_va == yb_va).all()
        maj = lambda X: (X.reshape(len(X), n, 3).sum(axis=2) >= 2).astype(float)
        inputs = {'majority': (maj(Xq_tr), maj(Xq_va)), 'basis': (Xb_tr, Xb_va), 'all': (Xq_tr, Xq_va)}
        for name, (A, B) in inputs.items():
            models = {'logreg': LogisticRegression(max_iter=5000),
                      'mlp10': MLPClassifier((10,), learning_rate_init=0.05, batch_size=200,
                                             max_iter=100, random_state=seed)}
            for mname, m in models.items():
                m.fit(A, y_tr)
                rows.append(dict(n=n, seed=seed, input=name, n_inputs=A.shape[1], model=mname,
                                 val_acc=m.score(B, y_va)))
df = pd.DataFrame(rows)
df.to_csv(out, index=False)

for n in (12, 9):
    q = np.array([qnn_acc(f'qrac_{n}', k) for k in range(1, 21)])
    b = np.array([qnn_acc(f'EC_{n}', k) for k in range(1, 21)])
    print(f'\n=== {n} qubits | QRAC-encoded QNN {q.mean():.3f} +- {q.std(ddof=1):.3f} | '
          f'basis-encoded QNN {b.mean():.3f} +- {b.std(ddof=1):.3f}')
    print(f"{'input':9s} {'bits':>4s} {'model':7s} val_acc          QRAC-QNN minus model (paired p)   basis-QNN minus model (paired p)")
    for (inp, mod), g in df[df.n == n].groupby(['input', 'model'], sort=False):
        a = g.sort_values('seed').val_acc.values
        pq, pb = stats.ttest_rel(q, a).pvalue, stats.ttest_rel(b, a).pvalue
        print(f'{inp:9s} {g.n_inputs.iloc[0]:4d} {mod:7s} {a.mean():.3f} +- {a.std(ddof=1):.3f}   '
              f'{q.mean() - a.mean():+.3f} (p = {pq:.2g})                {b.mean() - a.mean():+.3f} (p = {pb:.2g})')
