"""Settings of the paper and selection of the samples of one run (shared by qrac_qnn.py,
analyze_results.py and classical_baselines.py)."""
import os
import numpy as np

SETTINGS = {   # name: (task, encoding, number of qubits, data file(s))
    'qrac_12': ('classify', 'qrac', 12, ['reduced_dataset_36pixels_QRAC.npz']),
    'EC_12':   ('classify', 'basis', 12, ['reduced_dataset_12pixels_V2.npz']),
    'qrac_9':  ('classify', 'qrac', 9, ['reduced_dataset_27pixels_QRAC.npz']),
    'EC_9':    ('classify', 'basis', 9, ['reduced_dataset_9pixels_V2.npz']),
    'sum_12':  ('sum', 'multiplexed', 12, ['reduced_dataset_12pixels_V1.npz',
                                           'reduced_dataset_12pixels_V2.npz',
                                           'reduced_dataset_12pixels_V3.npz']),
    'sum_9':   ('sum', 'multiplexed', 9, ['reduced_dataset_9pixels_V1.npz',
                                          'reduced_dataset_9pixels_V2.npz',
                                          'reduced_dataset_9pixels_V3.npz']),
}


def select_samples(setting, data_dir):
    """Samples of one run; uses numpy's global random state (seeded by the caller).
    classify: the first 300 samples of each class in stored order, shuffled.
    sum:      each of the three files balanced to equal class sizes, then 1000 random
              triples (one image from each file), balanced on the composite label."""
    task, encoder, n, files = SETTINGS[setting]

    def load01(fname):
        d = np.load(os.path.join(data_dir, fname))
        X, y = d['images'], d['labels']
        m = (y == 0) | (y == 1)
        return X[m], y[m]

    if task == 'classify':
        Xf, yf = load01(files[0])
        sel = np.concatenate([np.where(yf == 0)[0][:300], np.where(yf == 1)[0][:300]])
        Xs, ys = Xf[sel], yf[sel]
        perm = np.random.permutation(len(Xs))
        Xs, ys = Xs[perm], ys[perm]
    else:
        versions = []
        for f in files:
            Xv, yv = load01(f)
            i0, i1 = np.where(yv == 0)[0], np.where(yv == 1)[0]
            m = min(len(i0), len(i1))
            bal = np.concatenate([np.random.choice(i0, m, replace=False), np.random.choice(i1, m, replace=False)])
            np.random.shuffle(bal)
            versions.append((Xv[bal], yv[bal]))
        (X1, y1), (X2, y2), (X3, y3) = versions
        feats, labs = [], []
        for _ in range(1000):
            idx = np.random.choice(len(X1), size=3, replace=True)
            feats.append([X1[idx[0]], X2[idx[1]], X3[idx[2]]])
            labs.append(1 if (y1[idx[0]] + y2[idx[1]] + y3[idx[2]]) == 2 else 0)
        feats, labs = np.array(feats), np.array(labs)
        i0, i1 = np.where(labs == 0)[0], np.where(labs == 1)[0]
        m = min(len(i0), len(i1))
        bal = np.concatenate([np.random.choice(i0, m, replace=False), np.random.choice(i1, m, replace=False)])
        np.random.shuffle(bal)
        Xs, ys = feats[bal], labs[bal]
    return Xs, ys
