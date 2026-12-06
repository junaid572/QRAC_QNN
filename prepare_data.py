"""Build the processed datasets in data/ from the MNIST training set.

Steps (Section "Data preparation" of the paper):
  1. MNIST training images (60,000, 28x28), pixel values / 255, binarized with threshold 0.05.
  2. Keep digits 0 and 1 and delete duplicate images.
  3. Pixel importance score  s_j = Var_c(mu_cj) / (mean_c Var(x_j | c) + 1e-8)  over the two classes.
  4. Keep the 36 pixels with the highest score and delete duplicate 36-pixel samples
     (2,712 samples remain; see CONFLICT_LABELS for the three patterns that occur in both classes).
  5. QRAC files: the 36 pixels are sorted by descending score and grouped in triples
     (rank k, k+12, k+24), so each qubit gets one high-, one medium- and one low-score pixel.
     The 27-pixel file is built the same way from the 27 highest-scoring of these 36 pixels
     (score recomputed on the 36-pixel dataset), triples (k, k+9, k+18) in ascending score.
  6. Basis-encoding / composite-task files: the 12 (9) highest-scoring of the 36 pixels,
     in three column orders V1 (ascending score), V2 (descending score) and V3 (V1 rolled
     by 4 (3) positions). V1, V2 and V3 are the three images of the composite task.

Every file keeps the same sample order, so row i is the same image in all files.

usage:  python prepare_data.py [--mnist data/mnist_train.npz] [--out data]
data/mnist_train.npz holds the 60,000 MNIST training images and labels (the training split
of the Keras MNIST file, https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz,
which can also be given with --mnist).
"""
import argparse, os
import numpy as np

def load_mnist(path):
    d = np.load(path)
    if 'x_train' in d.files:                 # Keras file
        return d['x_train'], d['y_train']
    return d['images'], d['labels']          # plain (images, labels) file


def score(X, y):
    """Fisher-style score per column for two classes."""
    within = np.zeros(X.shape[1])
    means = []
    for c in (0, 1):
        Xc = X[y == c]
        within += np.var(Xc, axis=0)
        means.append(np.mean(Xc, axis=0))
    within /= 2
    between = np.var(np.stack(means), axis=0)
    return between / (within + 1e-8)


# Three 36-pixel patterns occur in both classes. When duplicates are deleted, one copy of each
# pattern is kept, and the label of that copy depends on which copy is kept. The labels of the
# published files are fixed here (pixels in the column order of reduced_dataset_36pixels_QRAC.npz).
CONFLICT_LABELS = {'000000000000000000000000000000000000': 0,   # 12 copies of digit 0, 1 of digit 1
                   '000000000000000100000100000000100100': 0,   # 1 copy of each digit
                   '100110100110100100100100100101101100': 1}   # 1 copy of each digit


def resolve_conflicts(X36_all, y, X36, X36q, y36):
    _, inv = np.unique(X36_all, axis=0, return_inverse=True)
    inv = inv.ravel()
    y36 = y36.copy()
    for k in range(len(X36)):
        lab = y[inv == k]
        if len(set(lab)) > 1:
            y36[k] = CONFLICT_LABELS[''.join(str(int(v)) for v in X36q[k])]
            print(f'  pattern in both classes ({(lab == 0).sum()} x digit 0, '
                  f'{(lab == 1).sum()} x digit 1) -> label {y36[k]}')
    return y36


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mnist', default=os.path.join('data', 'mnist_train.npz'),
                    help='MNIST training set .npz (Keras format, or arrays images/labels)')
    ap.add_argument('--out', default='data')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    save = lambda name, **kw: np.savez_compressed(os.path.join(args.out, name), **kw)

    images, labels = load_mnist(args.mnist)
    images = (images / 255.0 > 0.05).astype(np.float32)

    # 2. digits 0 and 1, duplicate images removed
    m = (labels == 0) | (labels == 1)
    X, idx = np.unique(images[m].reshape(m.sum(), -1), axis=0, return_index=True)
    y = labels[m][idx].astype(np.int64)
    print(f'digits 0/1: {m.sum()} images, {len(X)} distinct')

    # 3-4. 36 highest-scoring pixels, duplicate samples removed
    s784 = score(X, y)
    top36 = np.argsort(s784)[-36:]
    X36, idx = np.unique(X[:, top36], axis=0, return_index=True)
    y36 = y[idx]

    # 5. 36-pixel QRAC file: descending score, triples (k, k+12, k+24)
    order = np.argsort(s784[top36])[::-1]
    triples = [j for k in range(12) for j in (k, k + 12, k + 24)]
    cols = order[triples]
    X36q, top36q = X36[:, cols], top36[cols]
    y36 = resolve_conflicts(X[:, top36], y, X36, X36q, y36)
    print(f'36 pixels: {len(X36)} distinct samples (class 0: {(y36 == 0).sum()}, class 1: {(y36 == 1).sum()})')
    save('reduced_dataset_36pixels_QRAC.npz', images=X36q, labels=y36, top36_idx=top36q)

    # score recomputed on the 36-pixel QRAC dataset; indices below are columns of X36q
    s36 = score(X36q, y36)
    top27 = np.argsort(s36)[-27:]
    triples = [j for k in range(9) for j in (k, k + 9, k + 18)]
    top27 = top27[triples]
    save('reduced_dataset_27pixels_QRAC.npz', images=X36q[:, top27], labels=y36, top27_idx=top27)

    # 6. 12 and 9 pixels in three column orders
    for n, shift in ((12, 4), (9, 3)):
        top = np.argsort(s36)[-n:]
        Xn = X36q[:, top]
        for v, Xv in (('V1', Xn), ('V2', Xn[:, ::-1]), ('V3', np.roll(Xn, shift=shift, axis=1))):
            save(f'reduced_dataset_{n}pixels_{v}.npz', images=Xv, labels=y36, **{f'top{n}_idx': top})
    print('written to', os.path.abspath(args.out))


if __name__ == '__main__':
    main()
