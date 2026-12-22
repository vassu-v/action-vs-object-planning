"""Round-3 controls (reviews/round3_full.md M2, blind MAJOR 1): separate width, label
richness and output format (learned vs fixed rank) in the named world of fsexp/r3.py.

Arms (all on the slot heads' training pool and the same eval worlds as r3.py / setdec.py):
  slot256   mlp(d->256->256->62), CE on the slot                    (= slot_big replicate)
  slot512   same, hidden 512                                         [A: width]
  set256    mlp(d->256->256->640), BCE on the name set + fixed rank  [A: width]
  set512    mlp(d->512->512->640), BCE + fixed rank                  (= set20k replicate)
  rank2s    set512 frozen; rank MLP(640 sigmoid probs ->256->256->62), CE  [B two-stage]
  rankOr    rank MLP trained on the TRUE set indicator (oracle input); evaluated on the true
            set (rankOr_true: is the rank function itself learnable?) and on set512's
            decoded probabilities (rankOr_dec)                        [B]
  e2e       set512 trunk -> 640 logits -> sigmoid -> rank MLP -> 62; loss CE + BCE, joint [B e2e]
  aux256 / aux512  shared 2-layer trunk (h) with two linear heads: 62 slot logits (CE) and
            640 set logits (BCE); loss CE + BCE                      [C: label richness]
Masking (D): every slot-output arm is scored twice: argmax over slots 1..N (the N docs
slots; "mN", same N the fixed rank step gets) and over slots 0..N+1 (all present files;
"mF", as r3.py did with [:len(files)]).
Budgets: b20k = first 20 000 episodes, 6000 steps of 256; b100k = 100 000 episodes, 15 000 steps.
"""
import argparse, json, random, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
FS = HERE.parent
sys.path.insert(0, str(FS / "orig")); sys.path.insert(0, str(FS / "fsexp")); sys.path.insert(0, str(FS / "round2"))
import numpy as np
import torch
import torch.nn as nn
import run as R
from world_named import NamedWorld, NamedPerception, T_POOL, D_POOL
from setdec import NAMES, NID, ND, rank_decode

MAXF = 62
F = nn.functional


def mlp(i, o, h):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class Aux(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.trunk = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        s.slot = nn.Linear(h, MAXF); s.set = nn.Linear(h, len(NAMES))

    def forward(s, x):
        t = s.trunk(x); return s.slot(t), s.set(t)


class E2E(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.setd = mlp(d, len(NAMES), 512); s.rank = mlp(len(NAMES), MAXF, 256)

    def forward(s, x):
        l = s.setd(x); return s.rank(torch.sigmoid(l)), l


def gen(P, n, rng):
    G = np.zeros((n, P.d), np.float32); Ys = np.zeros((n, len(NAMES)), np.float32); Y = np.zeros(n, np.int64)
    for i in range(n):
        N = rng.randint(2, 60)
        w = NamedWorld.controlled_named(P, N, rng); s = w.snapshot()
        G[i] = s["global"]; Y[i] = 1 + w.k
        for f in w.files:
            if f.startswith("docs/"):
                Ys[i, NID[f[5:-4]]] = 1.0
        if i % 5000 == 4999:
            P._cache = {k: v for k, v in P._cache.items() if not k.startswith("C|")}
    P._cache = {k: v for k, v in P._cache.items() if not k.startswith("C|")}
    return torch.tensor(G), torch.tensor(Ys), torch.tensor(Y)


def fit(net, lossfn, n, steps, seed):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(steps):
        idx = torch.randint(0, n, (256,))
        opt.zero_grad(); l = lossfn(idx); l.backward(); opt.step()
    return float(l.detach())


def train_all(G, Ys, Y, n, steps, d, seed, arms):
    nets, info = {}, {}
    sd = 1000 * d + seed + 31
    def ce(net, X):
        return lambda idx: F.cross_entropy(net(X[idx]), Y[idx])
    def bce(net, X):
        return lambda idx: F.binary_cross_entropy_with_logits(net(X[idx]), Ys[idx])
    for h in (256, 512):
        if f"slot{h}" in arms:
            torch.manual_seed(sd + h); net = mlp(d, MAXF, h); info[f"slot{h}"] = fit(net, ce(net, G), n, steps, sd); nets[f"slot{h}"] = net
        if f"set{h}" in arms or (h == 512 and ({"rank2s", "rankOr"} & set(arms))):
            torch.manual_seed(sd + h + 1); net = mlp(d, len(NAMES), h); info[f"set{h}"] = fit(net, bce(net, G), n, steps, sd); nets[f"set{h}"] = net
        if f"aux{h}" in arms:
            torch.manual_seed(sd + h + 2); net = Aux(d, h)
            def lf(idx, net=net):
                a, b = net(G[idx]); return F.cross_entropy(a, Y[idx]) + F.binary_cross_entropy_with_logits(b, Ys[idx])
            info[f"aux{h}"] = fit(net, lf, n, steps, sd); nets[f"aux{h}"] = net
    if "rank2s" in arms:
        with torch.no_grad():
            Pr = torch.sigmoid(nets["set512"](G[:n]))
        torch.manual_seed(sd + 3); net = mlp(len(NAMES), MAXF, 256)
        info["rank2s"] = fit(net, lambda idx: F.cross_entropy(net(Pr[idx]), Y[idx]), n, steps, sd); nets["rank2s"] = net
        del Pr
    if "rankOr" in arms:
        torch.manual_seed(sd + 4); net = mlp(len(NAMES), MAXF, 256)
        info["rankOr"] = fit(net, lambda idx: F.cross_entropy(net(Ys[idx]), Y[idx]), n, steps, sd); nets["rankOr"] = net
    if "e2e" in arms:
        torch.manual_seed(sd + 5); net = E2E(d)
        def lf(idx):
            a, b = net(G[idx]); return F.cross_entropy(a, Y[idx]) + F.binary_cross_entropy_with_logits(b, Ys[idx])
        info["e2e"] = fit(net, lf, n, steps, sd); nets["e2e"] = net
    # train accuracy (first 4000) for slot outputs
    with torch.no_grad():
        m = min(n, 4000); acc = {}
        for k, net in nets.items():
            out = slot_logits(k, net, nets, G[:m], Ys[:m])
            if out is not None:
                acc[k] = float((out.argmax(1) == Y[:m]).float().mean())
        info["train_acc"] = acc
    return nets, info


def slot_logits(k, net, nets, g, ys=None):
    if k.startswith("slot"):
        return net(g)
    if k.startswith("aux") or k == "e2e":
        return net(g)[0]
    if k == "rank2s":
        return net(torch.sigmoid(nets["set512"](g)))
    if k == "rankOr":
        return net(torch.sigmoid(nets["set512"](g)))   # rankOr_dec
    return None


def masked(lg, N):
    mN = 1 + int(np.argmax(lg[1:N + 1])); mF = int(np.argmax(lg[:N + 2]))
    return mN, mF


def run(d, seed, Ngrid, eps, out, budgets):
    torch.manual_seed(1000 * d + seed); np.random.seed(seed)
    P = NamedPerception(d)
    rng = random.Random(31 * seed + 7 * d + 3)          # same pool as r3.py / setdec.py
    nmax = max(b[1] for b in budgets)
    t0 = time.time(); G, Ys, Y = gen(P, nmax, rng); t1 = time.time()
    allnets, info = {}, {}
    for bname, n, steps, arms in budgets:
        nets, inf = train_all(G, Ys, Y, n, steps, d, seed, arms)
        allnets[bname] = nets; info[bname] = inf
    del G, Ys, Y
    t2 = time.time()
    erng = random.Random(9 * 10**6 + 997 * seed + d)    # same eval worlds as r3.py
    for N in Ngrid:
        for ep in range(eps):
            w = NamedWorld.controlled_named(P, N, erng); s = w.snapshot(); files = R.file_list(s)
            ti = files.index(w.target); assert ti == 1 + w.k
            ys = np.zeros(len(NAMES), np.float32)
            for f in w.files:
                if f.startswith("docs/"):
                    ys[NID[f[5:-4]]] = 1.0
            row = dict(kind="ctl", d=d, seed=seed, N=N, ep=ep, tgt=ti)
            g = torch.tensor(s["global"])[None]
            with torch.no_grad():
                for bname, nets in allnets.items():
                    for k, net in nets.items():
                        if k.startswith("set"):
                            sg, si, _, _ = rank_decode(net(g)[0].numpy(), N)
                            row[f"{k}_{bname}_fix"] = sg == ti; row[f"{k}_{bname}_fixinf"] = si == ti
                            continue
                        lg = slot_logits(k, net, nets, g)[0].numpy()
                        mN, mF = masked(lg, N)
                        kk = "rankOr_dec" if k == "rankOr" else k
                        row[f"{kk}_{bname}_mN"] = mN == ti; row[f"{kk}_{bname}_mF"] = mF == ti
                        if k == "rankOr":
                            lg = net(torch.tensor(ys)[None])[0].numpy(); mN, mF = masked(lg, N)
                            row[f"rankOr_true_{bname}_mN"] = mN == ti; row[f"rankOr_true_{bname}_mF"] = mF == ti
            out.write(json.dumps(row) + "\n")
        P._cache = {k: v for k, v in P._cache.items() if not k.startswith("C|")}
    out.write(json.dumps(dict(kind="ctltrain", d=d, seed=seed, info=info, t_data=t1 - t0,
                              t_train=t2 - t1, t_eval=time.time() - t2)) + "\n")


ARMS20 = ["slot256", "slot512", "set256", "set512", "rank2s", "rankOr", "e2e", "aux256", "aux512"]
ARMS100 = ["slot512", "set512", "rank2s", "aux512"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, nargs="+", default=[128, 256, 512])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--Ngrid", type=int, nargs="+", default=[2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60])
    ap.add_argument("--eps", type=int, default=40)
    ap.add_argument("--b100", action="store_true")
    ap.add_argument("--steps20", type=int, default=6000)
    ap.add_argument("--steps100", type=int, default=15000)
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    budgets = [("b20k", 20000, a.steps20, a.arms or ARMS20)]
    if a.b100:
        budgets = [("b100k", 100000, a.steps100, ARMS100)]
    with open(a.out, "a") as out:
        for seed in a.seeds:
            for d in a.d:
                t = time.time(); run(d, seed, a.Ngrid, a.eps, out, budgets); out.flush()
                print(f"ctl d={d} seed={seed} {time.time()-t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
