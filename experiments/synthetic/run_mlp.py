"""Learned decoders on the pooled vector (one fixed codebook per cell).

Models
  support   : MLP(z) -> M logits, BCE, decode top-N        (goal-blind, set recovery)
  goalcond  : MLP([z, c_t]) -> N logits, CE on position of t in sorted S
  goalblind : MLP(z) -> N logits, CE on position of t      (theoretical ceiling 1/N)
  perobject : shared MLP([c_j, c_t, c_j*c_t]) per slot -> softmax over the N slots
              (sees individual objects: violates the paper's pooling premise P4)

Training is online: every step draws fresh sets S from the cell's codebook.
Inputs are standardised with mean/std estimated on 10k training draws.
Writes results/mlp.csv: kind, d, M, N, model, seed, steps, test_n, acc, acc_pos_from_support
"""
import os
import sys
import csv
import time
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
sys.path.insert(0, os.path.dirname(__file__))
from common import make_codebook, cell_seed

HID = 512
STEPS = int(os.environ.get('MLP_STEPS', '2000'))
BATCH = 512
TEST_N = 2000


def mlp(i, o, h=HID):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


def draw(rng, C, N, B):
    M = C.shape[0]
    # argsort of random keys gives uniform random N-subsets quickly
    S = np.sort(np.argsort(rng.random((B, M)), axis=1)[:, :N], axis=1)
    z = C[S].mean(axis=1)
    ti = rng.integers(0, N, size=B)
    t = S[np.arange(B), ti]
    return S, z, t, ti


def train(model, batch_fn, loss_fn, steps, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        x, y = batch_fn()
        opt.zero_grad()
        loss = loss_fn(model(*x), y)
        loss.backward()
        opt.step()
        sched.step()
    return model


class PerObject(nn.Module):
    def __init__(self, d, h=128):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(3 * d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, X, g):  # X: B,N,d  g: B,d
        G = g[:, None, :].expand_as(X)
        return self.f(torch.cat([X, G, X * G], dim=-1)).squeeze(-1)


def run_cell(kind, d, M, N, models, seed=0):
    cb_seed = cell_seed("mlp", kind, M, d, seed)
    C = make_codebook(kind, M, d, cb_seed)
    rng = np.random.default_rng(cell_seed("mlp-train", kind, M, d, N, seed))
    torch.manual_seed(cell_seed("mlp-torch", kind, M, d, N, seed))
    _, zs, _, _ = draw(rng, C, N, 10000)
    zm, zsd = zs.mean(0), zs.std(0) + 1e-8
    cm, csd = C.mean(0), C.std(0) + 1e-8
    Ct = torch.tensor((C - cm) / csd, dtype=torch.float32)
    T = lambda a: torch.tensor(a, dtype=torch.float32)

    trng = np.random.default_rng(cell_seed("mlp-test", kind, M, d, N, seed))
    S_te, z_te, t_te, ti_te = draw(trng, C, N, TEST_N)
    zte = T((z_te - zm) / zsd)
    rows = []

    def batch_support():
        S, z, _, _ = draw(rng, C, N, BATCH)
        y = np.zeros((BATCH, M), dtype=np.float32)
        np.put_along_axis(y, S, 1.0, axis=1)
        return (T((z - zm) / zsd),), T(y)

    def batch_pos(goal):
        def f():
            S, z, t, ti = draw(rng, C, N, BATCH)
            x = T((z - zm) / zsd)
            if goal:
                return (torch.cat([x, Ct[t]], 1),), torch.tensor(ti)
            return (x,), torch.tensor(ti)
        return f

    for m in models:
        t0 = time.time()
        if m == "support":
            net = train(mlp(d, M), batch_support, nn.BCEWithLogitsLoss(), STEPS)
            with torch.no_grad():
                lg = net(zte).numpy()
            Sh = np.sort(np.argsort(-lg, axis=1)[:, :N], axis=1)
            exact = (Sh == S_te).all(1)
            pos = np.array([(t in set(sh)) and (np.sum(sh < t) == ti)
                            for sh, t, ti in zip(Sh, t_te, ti_te)])
            rows.append((m, exact.mean(), pos.mean()))
        elif m in ("goalcond", "goalblind"):
            g = m == "goalcond"
            net = train(mlp(2 * d if g else d, N), batch_pos(g), nn.CrossEntropyLoss(), STEPS)
            with torch.no_grad():
                x = torch.cat([zte, Ct[t_te]], 1) if g else zte
                acc = (net(x).argmax(1).numpy() == ti_te).mean()
            rows.append((m, acc, np.nan))
        elif m == "perobject":
            net = PerObject(d)

            def bf():
                S, _, t, ti = draw(rng, C, N, BATCH)
                return (Ct[S], Ct[t]), torch.tensor(ti)
            net = train(net, bf, nn.CrossEntropyLoss(), STEPS // 2)
            with torch.no_grad():
                acc = (net(Ct[S_te], Ct[t_te]).argmax(1).numpy() == ti_te).mean()
            rows.append((m, acc, np.nan))
        print(f"  {kind} d={d} M={M} N={N} {m}: {rows[-1][1]:.3f} ({time.time()-t0:.0f}s)", flush=True)
    return [(kind, d, M, N, m, seed, STEPS, TEST_N, f"{a:.4f}", "" if np.isnan(p) else f"{p:.4f}")
            for m, a, p in rows]


def main(plan_name):
    out = os.path.join(os.path.dirname(__file__), "results", f"mlp_{plan_name}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    new = not os.path.exists(out)
    f = open(out, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["kind", "d", "M", "N", "model", "seed", "steps", "test_n", "acc", "acc_pos_from_support"])
    plan = []
    NS = [2, 4, 8, 12, 16, 24, 32, 48]
    if plan_name in ("main", "gauss"):
        for d in (32, 64, 128):
            for M in (64, 256):
                for N in NS:
                    plan.append(("gaussian", d, M, N, ["support", "goalcond"]))
    if plan_name in ("main", "hash"):
        for d in (32, 64, 128):
            for M in (64, 256):
                for N in NS:
                    plan.append(("hash", d, M, N, ["support"]))
        for N in NS:
            plan.append(("gaussian", 128, 256, N, ["goalblind"]))
        for kind in ("gaussian", "hash"):
            for d in (32, 128):
                for N in (8, 32, 48):
                    plan.append((kind, d, 256, N, ["perobject"]))
    if plan_name == "long":
        for N in (4, 8, 16):
            plan.append(("gaussian", 64, 256, N, ["support", "goalcond"]))
    for kind, d, M, N, models in plan:
        for r in run_cell(kind, d, M, N, models):
            w.writerow(r)
        f.flush()
    f.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "main")
