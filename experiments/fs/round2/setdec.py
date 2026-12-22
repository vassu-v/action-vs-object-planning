"""Round-2 control (reviews/round2_full.md M4, round2_blind.md MAJOR 3-5).

Learned SET decoder + fixed rank step, in the named world of fsexp/r3.py.

  z (pooled snapshot vector, d)  --MLP-->  640 logits, one per known name (600 D + 40 T)
  trained with BCE on the multi-label indicator of the names present.
  Rank step (no parameters): target = argmax over the 40 T logits;
  distractor set = top N-1 D logits ("N given") or D names with p > 0.5 ("N inferred");
  slot = 1 + #(distractor names sorted before the target)   [same as r3.decode_slot].

So the learner gets what OMP gets (dictionary, implicitly through training; N or not;
the lexicographic order through the fixed rank step), and only has to learn z -> set.

Budgets match the slot heads of r3.py:
  set600   : first 600 episodes, 700 full-batch epochs          (= slot_orig)
  set20k   : 20 000 episodes, 6 000 minibatch steps of 256      (= slot_big, slotg_big)
  set100k  : 100 000 episodes, 15 000 minibatch steps of 256    (= slot_big5x of r3data)
The training pool is generated with the same rng as r3.py, so its first 20 000 episodes
are the slot heads' pool, and the eval worlds are the same eval worlds (same erng, Ngrid,
eps=40); omp is recomputed as an identity check against logs/r3_named_*.jsonl.

Also: omp_noN = OMP over the same dictionary with neither N nor the object count:
the pooled vector is used at its own (unknown) scale, OMP stops when the best normalised
correlation with the residual drops below 0.75*sqrt(2 ln M / d) (M = #atoms; constant
picked on worlds from a separate rng), capped at min(127, d-1) atoms, and the distractor set is every selected
D atom whose coefficient exceeds half the coefficient of the decoded target atom
(every present name enters the sum with the same weight, so this infers N).
"""
import argparse, json, random, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
FS = HERE.parent
sys.path.insert(0, str(FS / "orig")); sys.path.insert(0, str(FS / "fsexp"))
import numpy as np
import torch
import torch.nn as nn
import run as R
from world_named import NamedWorld, NamedPerception, T_POOL, D_POOL
from r3 import decoder_dict, decode_slot, omp

NAMES = list(D_POOL) + list(T_POOL)
NID = {n: i for i, n in enumerate(NAMES)}
ND = len(D_POOL)
D_SORTED_RANK = None


def mlp(i, o, h=512):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


def gen(P, n, rng):
    G = np.zeros((n, P.d), np.float32); Yset = np.zeros((n, len(NAMES)), np.float32)
    for i in range(n):
        N = rng.randint(2, 60)
        w = NamedWorld.controlled_named(P, N, rng); s = w.snapshot()
        G[i] = s["global"]
        for f in w.files:
            if f.startswith("docs/"):
                Yset[i, NID[f[5:-4]]] = 1.0
        if i % 5000 == 4999:
            P._cache = {k: v for k, v in P._cache.items() if not k.startswith("C|")}
    P._cache = {k: v for k, v in P._cache.items() if not k.startswith("C|")}
    return torch.tensor(G), torch.tensor(Yset)


def train(G, Y, n, steps, batch, d, seed):
    torch.manual_seed(seed)
    net = mlp(d, len(NAMES))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Gn, Yn = G[:n], Y[:n]
    for _ in range(steps):
        if batch is None:
            g, y = Gn, Yn
        else:
            idx = torch.randint(0, n, (batch,)); g, y = Gn[idx], Yn[idx]
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(net(g), y)
        loss.backward(); opt.step()
    return net, float(loss.detach())


def rank_decode(logit, N, t_names=T_POOL, d_names=D_POOL):
    lt = logit[ND:]; ld = logit[:ND]
    t = t_names[int(np.argmax(lt))]
    top = np.argsort(-ld)[:N - 1]
    slot_given = 1 + sum(1 for j in top if d_names[j] < t)
    inf = np.where(ld > 0)[0]          # sigmoid > 0.5
    slot_inf = 1 + sum(1 for j in inf if d_names[j] < t)
    return slot_given, slot_inf, t, len(inf) + 1


TAU_MULT = 0.75   # chosen on 135 worlds from a separate rng (not the eval worlds)


def omp_stop(A, y, K, tau):
    """OMP with a correlation stopping rule: stop when the best normalised correlation
    of an unused atom with the residual falls below tau. No N, no scale."""
    At = A.T; r = y.copy(); S = []; coef = np.zeros(len(A)); norms = np.linalg.norm(A, axis=1); x = None
    for _ in range(K):
        c = (A @ r) / norms / np.linalg.norm(r); c[S] = 0; j = int(np.argmax(np.abs(c)))
        if abs(c[j]) < tau and S:
            break
        S.append(j); x, *_ = np.linalg.lstsq(At[:, S], y, rcond=None); r = y - At[:, S] @ x
    coef[S] = x
    return coef


def omp_noN(A, labels, y, K):
    coef = omp_stop(A, y, K, TAU_MULT * np.sqrt(2 * np.log(len(A)) / A.shape[1]))
    Ts = [(coef[i], lab[1]) for i, lab in enumerate(labels) if lab[0] == "T"]
    cT, t = max(Ts)
    if cT <= 0:
        cT = 1e-12
    dset = [lab[1] for i, lab in enumerate(labels) if lab[0] == "D" and coef[i] > 0.5 * cT]
    return 1 + sum(1 for n in dset if n < t), t, len(dset) + 1


def run(d, seed, Ngrid, eps, out, n_max, budgets):
    torch.manual_seed(1000 * d + seed); np.random.seed(seed)
    P = NamedPerception(d)
    rng = random.Random(31 * seed + 7 * d + 3)      # same pool as r3.py run_r3 / run_r3data
    t0 = time.time()
    G, Y = gen(P, n_max, rng)
    t1 = time.time()
    nets, info = {}, {}
    for name, n, steps, batch in budgets:
        if n > n_max:
            continue
        net, loss = train(G, Y, n, steps, batch, d, 1000 * d + seed + 31)
        with torch.no_grad():
            m = min(n, 4000)
            pr = (net(G[:m]) > 0).float()
            info[name] = dict(loss=loss, train_bitacc=float((pr == Y[:m]).float().mean()),
                              train_setexact=float((pr == Y[:m]).all(1).float().mean()))
        nets[name] = net
    del G, Y
    t2 = time.time()
    A, labels = decoder_dict(P)
    erng = random.Random(9 * 10**6 + 997 * seed + d)  # same eval worlds as r3.py
    for N in Ngrid:
        for ep in range(eps):
            w = NamedWorld.controlled_named(P, N, erng); s = w.snapshot(); files = R.file_list(s)
            ti = files.index(w.target)
            row = dict(kind="setdec", d=d, seed=seed, N=N, ep=ep, tgt=ti)
            g = torch.tensor(s["global"])[None]
            with torch.no_grad():
                for name, net in nets.items():
                    sg, si, t, ninf = rank_decode(net(g)[0].numpy(), N)
                    row[name] = sg == ti; row[name + "_inferN"] = si == ti
                    row[name + "_tid"] = f"docs/{t}.txt" == w.target; row[name + "_Nhat"] = ninf
            gv = s["global"].astype(np.float64)
            coef = omp(A, gv * len(s["objects"]) * np.sqrt(3.0), 2 * N + 7)
            so, to = decode_slot(coef, labels, N)
            row["omp"] = so == ti
            sn, tn, nh = omp_noN(A, labels, gv, min(127, d - 1))
            row["omp_noN"] = sn == ti; row["omp_noN_tid"] = f"docs/{tn}.txt" == w.target; row["omp_noN_Nhat"] = nh
            out.write(json.dumps(row) + "\n")
        P._cache = {k: v for k, v in P._cache.items() if not k.startswith("C|")}
    out.write(json.dumps(dict(kind="setdectrain", d=d, seed=seed, info=info, t_data=t1 - t0,
                              t_train=t2 - t1, t_eval=time.time() - t2)) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, nargs="+", default=[32, 64, 128, 256, 512])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--Ngrid", type=int, nargs="+", default=[2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60])
    ap.add_argument("--eps", type=int, default=40)
    ap.add_argument("--n_max", type=int, default=100000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    budgets = [("set600", 600, 700, None), ("set20k", 20000, 6000, 256), ("set100k", 100000, 15000, 256)]
    with open(a.out, "a") as out:
        for seed in a.seeds:
            for d in a.d:
                t = time.time()
                run(d, seed, a.Ngrid, a.eps, out, a.n_max, budgets)
                out.flush()
                print(f"setdec d={d} seed={seed} {time.time()-t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
