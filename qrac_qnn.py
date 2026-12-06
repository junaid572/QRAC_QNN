"""QRAC-encoded quantum neural networks: batched GPU state-vector simulation and training.

Model (Section "Quantum neural network" of the paper): the encoded n-qubit product state,
4 layers of (Rx Ry Rz on every qubit + CNOT ring), a final Rx Ry Rz layer, <Z_i> on every
qubit, then a classical head Dense(10, ReLU) -> Dense(1). Trained with binary cross-entropy
and Adam (learning rate 0.05), batch size 200, 100 epochs.

Measurement estimator (1000 shots):
  forward:  each <Z_i> is the mean of 1000 shots (drawn as a binomial from the exact
            probability, which has the same distribution as sampling the shots)
  gradient: parameter shift, dE/dtheta = [E(theta+pi/2) - E(theta-pi/2)] / 2, with each
            shifted expectation also estimated from 1000 shots
All circuits of a batch and all 2K shifted copies are simulated together on the GPU.

Settings:
  qrac_12, qrac_9 : binary classification (digits 0/1), 3 pixels per qubit (QRAC)
  EC_12,   EC_9   : binary classification, 1 pixel per qubit (basis encoding)
  sum_12,  sum_9  : composite task, pixel i of three images on qubit i (QRAC);
                    label 1 if the three digits sum to 2

usage: python qrac_qnn.py --setting qrac_12 --seed 1 [--data data] [--out results/runs]
Writes <out>/<setting>/seed<k>/history.csv (per-epoch loss and accuracy) and summary.json.
"""
import argparse, json, math, os, random, socket, time
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from qrac_data import SETTINGS, select_samples


N_SHOT, NUM_LAYERS, BATCH = 1000, 4, 200
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CDT = torch.complex64


# ----------------------------------------------------------------- encoding
def qrac_qubit_state(b1, b2, b3):
    """3->1 QRAC state Rz(phi) Ry(theta)|0> with Bloch vector (2b1-1, 2b2-1, 2b3-1)/sqrt(3)."""
    x, y, z = 2*b1 - 1, 2*b2 - 1, 2*b3 - 1
    nrm = math.sqrt(x*x + y*y + z*z)
    x, y, z = x/nrm, y/nrm, z/nrm
    th, ph = math.acos(z), math.atan2(y, x)
    return np.array([math.cos(th/2) * np.exp(-0.5j*ph), math.sin(th/2) * np.exp(0.5j*ph)])


def product_state(qubit_states):
    """Qubit 0 is the most significant bit."""
    psi = np.array([1.0 + 0j])
    for s in qubit_states:
        psi = np.kron(psi, s)
    return psi


def encode(sample, encoder, n):
    if encoder == 'qrac':
        f = np.asarray(sample).flatten()
        return product_state([qrac_qubit_state(f[i], f[i+1], f[i+2]) for i in range(0, 3*n, 3)])
    if encoder == 'basis':
        f = np.asarray(sample).flatten()[:n]
        return product_state([np.array([0, 1.0+0j]) if b else np.array([1.0+0j, 0]) for b in f])
    # composite task: pixel i of each of the three images on qubit i
    f1, f2, f3 = (np.asarray(s).flatten() for s in sample)
    return product_state([qrac_qubit_state(f1[i], f2[i], f3[i]) for i in range(n)])


# ---------------------------------------------------------------- simulator
class Circuit:
    """num_layers x (Rx Ry Rz on each qubit + CNOT ring 0->1->...->n-1->0), then Rx Ry Rz.
    Parameter k = layer*3n + 3*qubit + {0: rx, 1: ry, 2: rz}; layer = num_layers is the
    final measurement-basis layer."""
    def __init__(self, n, num_layers):
        self.n, self.L, self.D = n, num_layers, 2**n
        self.K = (num_layers + 1) * 3 * n
        bits = (np.arange(self.D)[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1   # (D, n)
        b = bits.copy()
        for i in range(n):                       # CNOT(i -> i+1 mod n), applied in order
            t = (i + 1) % n
            b[:, t] ^= b[:, i]
        f = (b * (1 << (n - 1 - np.arange(n)))).sum(1)   # basis index b -> f(b)
        finv = np.empty(self.D, dtype=np.int64); finv[f] = np.arange(self.D)
        self.perm = torch.tensor(finv, device=DEV)       # psi'[j] = psi[finv[j]]
        self.zsign = torch.tensor(1 - 2*bits, dtype=torch.float32, device=DEV)   # (D, n)

    @staticmethod
    def fused(a):
        """U = Rz(c) Ry(b) Rx(a) for rows of angles a (R, 3) -> (R, 2, 2)."""
        ca, sa = torch.cos(a[:, 0]/2), torch.sin(a[:, 0]/2)
        cb, sb = torch.cos(a[:, 1]/2), torch.sin(a[:, 1]/2)
        rx = torch.stack([torch.stack([ca + 0j, -1j*sa], -1), torch.stack([-1j*sa, ca + 0j], -1)], -2)
        ry = torch.stack([torch.stack([cb + 0j, -sb + 0j], -1), torch.stack([sb + 0j, cb + 0j], -1)], -2)
        ez = torch.exp(-0.5j * a[:, 2].to(CDT))
        rz = torch.zeros(a.shape[0], 2, 2, dtype=CDT, device=a.device)
        rz[:, 0, 0], rz[:, 1, 1] = ez, ez.conj()
        return (rz @ ry.to(CDT) @ rx.to(CDT))

    def apply1(self, psi, U, q):
        R = psi.shape[0]
        v = psi.view(R, 2**q, 2, 2**(self.n - q - 1))
        return torch.einsum('rij,rajc->raic', U, v).reshape(R, self.D)

    def expectations(self, psi0, theta):
        """psi0 (R, D) complex, theta (R, K) float -> exact <Z_i> (R, n)."""
        psi, n = psi0, self.n
        for layer in range(self.L + 1):
            base = layer * 3 * n
            for q in range(n):
                psi = self.apply1(psi, self.fused(theta[:, base + 3*q: base + 3*q + 3]), q)
            if layer < self.L:
                psi = psi[:, self.perm]
        return (psi.real**2 + psi.imag**2) @ self.zsign


def sample_mean(E, shots=N_SHOT):
    """Mean of `shots` +-1 outcomes with exact mean E."""
    p = ((1 + E) / 2).clamp(0, 1)
    k = torch.binomial(torch.full_like(p, float(shots)), p)
    return 2 * k / shots - 1


class SampledPQC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, theta, psi0, circ, need_grad, chunk):
        B, K = psi0.shape[0], circ.K
        E = sample_mean(circ.expectations(psi0, theta.expand(B, K)))
        if need_grad:
            shift = torch.zeros(2*K, K, device=DEV)
            idx = torch.arange(K, device=DEV)
            shift[idx, idx] = math.pi / 2
            shift[K + idx, idx] = -math.pi / 2
            th = (theta.view(1, 1, K) + shift.view(1, 2*K, K)).expand(B, 2*K, K).reshape(-1, K)
            ps = psi0.repeat_interleave(2*K, dim=0)
            Es = torch.cat([sample_mean(circ.expectations(ps[i:i+chunk], th[i:i+chunk]))
                            for i in range(0, th.shape[0], chunk)]).view(B, 2*K, -1)
            ctx.save_for_backward((Es[:, :K] - Es[:, K:]) / 2)     # (B, K, n) jacobian
        return E

    @staticmethod
    def backward(ctx, g):
        (J,) = ctx.saved_tensors
        return torch.einsum('bn,bkn->k', g, J), None, None, None, None


class Model(torch.nn.Module):
    """Circuit parameters U(-0.05, 0.05) -> PQC -> Dense(10, relu) -> Dense(1); Glorot-uniform weights, zero biases."""
    def __init__(self, n, num_layers):
        super().__init__()
        self.circ = Circuit(n, num_layers)
        self.theta = torch.nn.Parameter(torch.empty(self.circ.K).uniform_(-0.05, 0.05))
        self.d1, self.d2 = torch.nn.Linear(n, 10), torch.nn.Linear(10, 1)
        for d in (self.d1, self.d2):
            torch.nn.init.xavier_uniform_(d.weight); torch.nn.init.zeros_(d.bias)

    chunk = 1 << 16

    def forward(self, psi0):
        E = SampledPQC.apply(self.theta, psi0, self.circ, self.training, self.chunk)
        return self.d2(torch.relu(self.d1(E))).squeeze(-1)


# ------------------------------------------------------------------- main
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--setting', required=True); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--data', default='data'); ap.add_argument('--out', default=os.path.join('results', 'runs'))
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--chunk', type=int, default=1 << 16, help='rows per simulation chunk (memory)')
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    task, encoder, n, files = SETTINGS[args.setting]
    run_dir = os.path.join(args.out, args.setting, f'seed{args.seed}')
    os.makedirs(run_dir, exist_ok=True)

    Xs, ys = select_samples(args.setting, args.data)
    states = np.array([encode(s, encoder, n) for s in Xs])
    S_tr, S_va, y_tr, y_va = train_test_split(states, ys, test_size=0.2, shuffle=True,
                                              stratify=ys, random_state=42)
    S_tr, S_va = (torch.tensor(a, dtype=CDT, device=DEV) for a in (S_tr, S_va))
    y_tr, y_va = (torch.tensor(a, dtype=torch.float32, device=DEV) for a in (y_tr, y_va))

    model = Model(n, NUM_LAYERS).to(DEV)
    model.chunk = args.chunk
    opt = torch.optim.Adam(model.parameters(), lr=0.05, eps=1e-7)
    bce = torch.nn.BCEWithLogitsLoss()

    def evaluate(S, y):
        model.eval()
        with torch.no_grad():
            lo, co = 0.0, 0
            for i in range(0, len(y), BATCH):
                z = model(S[i:i+BATCH])
                lo += bce(z, y[i:i+BATCH]).item() * len(z)
                co += ((z > 0).float() == y[i:i+BATCH]).sum().item()
        return lo / len(y), co / len(y)

    rows, t0 = [], time.time()
    for ep in range(args.epochs):
        model.train()
        order = torch.randperm(len(y_tr), device=DEV)          # reshuffled every epoch
        lo, co = 0.0, 0
        for i in range(0, len(y_tr), BATCH):
            b = order[i:i+BATCH]
            z = model(S_tr[b])
            loss = bce(z, y_tr[b])
            opt.zero_grad(); loss.backward(); opt.step()
            lo += loss.item() * len(b); co += ((z.detach() > 0).float() == y_tr[b]).sum().item()
        vl, va = evaluate(S_va, y_va)
        if DEV.type == 'cuda':
            torch.cuda.synchronize()
        rows.append([ep + 1, lo / len(y_tr), co / len(y_tr), vl, va, time.time() - t0])
        print(f"epoch {ep+1} loss {rows[-1][1]:.4f} acc {rows[-1][2]:.4f} val_loss {vl:.4f} "
              f"val_acc {va:.4f} t={rows[-1][5]:.1f}s", flush=True)
        np.savetxt(os.path.join(run_dir, 'history.csv'), np.array(rows), delimiter=',',
                   header='epoch,loss,accuracy,val_loss,val_accuracy,elapsed_s', comments='',
                   fmt=['%d', '%.6f', '%.6f', '%.6f', '%.6f', '%.2f'])
    info = dict(setting=args.setting, seed=args.seed, n_qubits=n, shots=N_SHOT, layers=NUM_LAYERS,
                training='1000-shot parameter shift',
                batch_size=BATCH, epochs=args.epochs, host=socket.gethostname(),
                device=torch.cuda.get_device_name(0) if DEV.type == 'cuda' else 'cpu',
                torch=torch.__version__, trainable_params=sum(p.numel() for p in model.parameters()),
                n_train=len(y_tr), n_val=len(y_va), train_seconds=round(time.time() - t0, 1))
    json.dump(info, open(os.path.join(run_dir, 'summary.json'), 'w'), indent=2)
    open(os.path.join(run_dir, 'DONE'), 'w').write('ok\n')
    print('finished', json.dumps(info))
