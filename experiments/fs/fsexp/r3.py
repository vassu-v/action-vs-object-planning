"""R2 + R3 (review round 1, items 6, 7, 11, 12): selection-probe-only experiments.

  r2 : original controlled world (fixed target, names not embedded). Training data is
       generated exactly as in run.py (run.gen_dataset, 600 trajectories, all kinds,
       one-hot task goal); pointer heads with query from {pooled+goal, goal-only,
       pooled-only} trained with run.py's recipe (700 full-batch epochs, Adam 1e-3),
       plus the zero-parameter template scorer <e_i, e_target> (e_target taken from a
       training episode).
  r3 : named world (world_named.py): names are embedded, target varies per episode
       (drawn from a 40-name pool disjoint from the distractor pool). Heads:
         slot_orig   original FileArgNet(pooled) -> slot logits, original recipe
                     (600 identity episodes, 700 full-batch epochs)
         slot_big    same net, 20000 episodes, 6000 minibatch steps (batch 256)
         slotg_big   FileArgNet([pooled, z(P|target path)]): the goal NAMES the target
                     (goal-conditioned slot head), same big recipe
         ptr_pg / ptr_g / ptr_p  pointer, query from pooled+goal / goal-only / pooled-only
                     (goal = constant task one-hot here), 3000 episodes, 3000 steps
         perobj      MLP([e_i, goal]) per object
         tmpl_ex     zero-parameter template <e_i, e_target of one training episode>
         tmpl_mean   template with the mean training-target embedding (no trained weights)
         mf, omp     explicit decoders of the target's slot from the pooled vector only:
                     score every known name by <g, z(P|name)> (mf) or orthogonal matching
                     pursuit over the dictionary of all known name/meta/dir/base vectors
                     (omp); target = best T-name, distractors = best N-1 D-names,
                     slot = 1 + #(distractor names sorted before the target).
                     These show whether the slot is recoverable from z at (d, N).
Output: one JSONL row per eval episode with top-1 correctness for every head.
"""
import argparse, json, random, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "orig")); sys.path.insert(0, str(HERE))
import numpy as np
import torch
import torch.nn as nn
from Core.training import FileArgNet
import run as R
from world import World, Perception, TARGET, DIRS, BASE_FILES
from world_named import NamedWorld, NamedPerception, T_POOL, D_POOL

MAXF = 62  # 60 docs + 2 base files


def mlp(i, o, h=256):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


def pad(Es):
    F = max(len(e) for e in Es); d = Es[0].shape[1]
    E = np.zeros((len(Es), F, d), np.float32); M = np.zeros((len(Es), F), bool)
    for i, e in enumerate(Es):
        E[i, :len(e)] = e; M[i, :len(e)] = True
    return torch.tensor(E), torch.tensor(M)


def train_ce(params, logit_fn, n, steps, batch=None, lr=1e-3):
    """batch=None -> full batch for `steps` epochs; else minibatch steps."""
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        idx = None if batch is None else torch.randint(0, n, (batch,))
        opt.zero_grad(); lg, y = logit_fn(idx)
        loss = nn.functional.cross_entropy(lg, y); loss.backward(); opt.step()
    return loss.item()


def pointer_heads(Es, G, Gl, Y, d, steps, batch):
    Et, Mt = pad(Es)
    variants = {"ptr_pg": lambda g, gl: torch.cat([g, gl], 1), "ptr_g": lambda g, gl: gl,
                "ptr_p": lambda g, gl: g}
    nets = {}
    for name, f in variants.items():
        net = mlp(f(G[:1], Gl[:1]).shape[1], d)

        def lf(idx, net=net, f=f):
            g, gl, E, M, y = (G, Gl, Et, Mt, Y) if idx is None else (G[idx], Gl[idx], Et[idx], Mt[idx], Y[idx])
            lg = torch.einsum("bd,bfd->bf", net(f(g, gl)), E) / np.sqrt(d)
            return lg.masked_fill(~M, -1e9), y
        loss = train_ce(net.parameters(), lf, len(Y), steps, batch)
        nets[name] = (net, f, loss)
    return nets


def score_pointer(nets, E, g, gl):
    out = {}
    with torch.no_grad():
        for k, (net, f, _) in nets.items():
            out[k] = int(np.argmax((E @ net(f(g, gl))[0]).numpy()))
    return out


# ------------------------------------------------------------------ R2
def run_r2(d, seed, Ngrid, eps, out):
    R.set_seed(1000 * d + seed)
    P = Perception(d)
    rng = random.Random(seed * 7919 + d)
    data = R.gen_dataset(P, 600, rng)            # identical to run.py's training data
    rows = R.build_head_data(data)
    G = torch.tensor(np.stack([r[0] for r in rows])); Gl = torch.tensor(np.stack([r[1] for r in rows]))
    Y = torch.tensor([r[3] for r in rows])
    nets = pointer_heads([r[2] for r in rows], G, Gl, Y, d, 700, None)
    ex = next(s for s in data if s["action"].args and s["action"].args[0] == TARGET)
    e_t = ex["state_before"]["objects"]["file:" + TARGET]
    erng = random.Random(5 * 10**6 + 997 * seed + d)
    for N in Ngrid:
        for ep in range(eps):
            w = World.controlled(P, N, erng); s = w.snapshot(); files = R.file_list(s)
            E = np.stack([s["objects"]["file:" + f] for f in files]); ti = files.index(TARGET)
            pr = score_pointer(nets, torch.tensor(E), torch.tensor(s["global"])[None],
                               torch.tensor(R.goal_vec("ident"))[None])
            row = dict(kind="r2", d=d, seed=seed, N=N, ep=ep, tgt=ti)
            row.update({k: v == ti for k, v in pr.items()})
            row["tmpl_ex"] = int(np.argmax(E @ e_t)) == ti
            out.write(json.dumps(row) + "\n")
    out.write(json.dumps(dict(kind="r2train", d=d, seed=seed, loss={k: v[2] for k, v in nets.items()})) + "\n")


# ------------------------------------------------------------------ R3
def gen_named(P, n, rng):
    eps = []
    for _ in range(n):
        N = rng.randint(2, 60)
        w = NamedWorld.controlled_named(P, N, rng); s = w.snapshot(); files = R.file_list(s)
        ti = files.index(w.target)
        assert ti == 1 + w.k
        eps.append(dict(g=s["global"], E=np.stack([s["objects"]["file:" + f] for f in files]), y=ti,
                        gname=P.name_vec(w.target), files=files, target=w.target))
    return eps


def decoder_dict(P, Nmax=60):
    atoms, labels = [], []
    for n in D_POOL:
        atoms.append(P.name_vec(f"docs/{n}.txt")); labels.append(("D", n))
    for n in T_POOL:
        atoms.append(P.name_vec(f"docs/{n}.txt")); labels.append(("T", n))
    for L in range(11, 42):
        atoms.append(P._z("M|" + f"FILE|.txt|docs|{L}")); labels.append(("x", L))
    # known constant objects: base files and dirs at every possible child count
    for f, c in BASE_FILES.items():
        atoms.append(P.file_vec(f, c)); labels.append(("x", f))
    for dn in DIRS:
        for nc in ([Nmax and k for k in range(1, Nmax + 1)] if dn == "docs" else [0, 1]):
            atoms.append(P.dir_vec(dn, nc)); labels.append(("x", dn + str(nc)))
    A = np.stack(atoms).astype(np.float64)
    return A, labels


def decode_slot(scores, labels, N):
    Ds = [(scores[i], lab[1]) for i, lab in enumerate(labels) if lab[0] == "D"]
    Ts = [(scores[i], lab[1]) for i, lab in enumerate(labels) if lab[0] == "T"]
    t = max(Ts)[1]
    dset = [n for _, n in sorted(Ds, reverse=True)[:N - 1]]
    return 1 + sum(1 for n in dset if n < t), t


def omp(A, y, k):
    """Plain OMP: A (atoms x d), y (d,). Returns coefficient vector."""
    At = A.T; r = y.copy(); S = []; coef = np.zeros(len(A))
    norms = np.linalg.norm(A, axis=1)
    for _ in range(min(k, A.shape[1] - 1)):
        c = (A @ r) / norms
        c[S] = 0
        S.append(int(np.argmax(np.abs(c))))
        x, *_ = np.linalg.lstsq(At[:, S], y, rcond=None)
        r = y - At[:, S] @ x
    coef[S] = x
    return coef


def run_r3(d, seed, Ngrid, eps, out, n_big, steps_big):
    torch.manual_seed(1000 * d + seed); np.random.seed(seed)
    P = NamedPerception(d)
    rng = random.Random(31 * seed + 7 * d + 3)
    t0 = time.time()
    big = gen_named(P, n_big, rng)
    t1 = time.time()
    G = torch.tensor(np.stack([e["g"] for e in big])); Y = torch.tensor([e["y"] for e in big])
    GN = torch.tensor(np.stack([e["gname"] for e in big]))
    heads, info = {}, {}
    # slot, original recipe: first 600 episodes, 700 full-batch epochs
    net = FileArgNet(d, MAXF)
    info["slot_orig"] = train_ce(net.parameters(), lambda idx: (net(G[:600]), Y[:600]), 600, 700, None)
    heads["slot_orig"] = net
    net = FileArgNet(d, MAXF)
    info["slot_big"] = train_ce(net.parameters(),
                                lambda idx: (net(G[idx]), Y[idx]), n_big, steps_big, 256)
    heads["slot_big"] = net
    GG = torch.cat([G, GN], 1)
    net = FileArgNet(2 * d, MAXF)
    info["slotg_big"] = train_ce(net.parameters(), lambda idx: (net(GG[idx]), Y[idx]), n_big, steps_big, 256)
    heads["slotg_big"] = net
    # train accuracy of the slot heads (overfitting check)
    with torch.no_grad():
        info["train_acc"] = {"slot_orig": float((heads["slot_orig"](G[:600]).argmax(1) == Y[:600]).float().mean()),
                             "slot_big": float((heads["slot_big"](G[:4000]).argmax(1) == Y[:4000]).float().mean()),
                             "slotg_big": float((heads["slotg_big"](GG[:4000]).argmax(1) == Y[:4000]).float().mean())}
    # pointer heads and per-object scorer on 3000 episodes
    sub = big[:3000]
    Gs = G[:3000]; Gl = torch.ones(3000, 1); Ys = Y[:3000]
    nets = pointer_heads([e["E"] for e in sub], Gs, Gl, Ys, d, 1500, 256)
    po = mlp(d + 1, 1, h=64)
    Et, Mt = pad([e["E"] for e in sub])

    def lf(idx):
        E, M, y = Et[idx], Mt[idx], Ys[idx]
        sc = po(torch.cat([E, torch.ones(*E.shape[:2], 1)], -1)).squeeze(-1)
        return sc.masked_fill(~M, -1e9), y
    info["perobj"] = train_ce(po.parameters(), lf, 3000, 1500, 256)
    del Et, Mt
    e_ex = big[0]["E"][big[0]["y"]]
    e_mean = np.mean([e["E"][e["y"]] for e in big[:3000]], 0)
    A, labels = decoder_dict(P)
    t2 = time.time()
    erng = random.Random(9 * 10**6 + 997 * seed + d)
    for N in Ngrid:
        for ep in range(eps):
            w = NamedWorld.controlled_named(P, N, erng); s = w.snapshot(); files = R.file_list(s)
            ti = files.index(w.target)
            E = np.stack([s["objects"]["file:" + f] for f in files])
            g = torch.tensor(s["global"])[None]; gn = torch.tensor(P.name_vec(w.target))[None]
            row = dict(kind="r3", d=d, seed=seed, N=N, ep=ep, tgt=ti)
            with torch.no_grad():
                for k in ["slot_orig", "slot_big"]:
                    lg = heads[k](g)[0].numpy()[:len(files)]; row[k] = int(np.argmax(lg)) == ti
                lg = heads["slotg_big"](torch.cat([g, gn], 1))[0].numpy()[:len(files)]
                row["slotg_big"] = int(np.argmax(lg)) == ti
            pr = score_pointer(nets, torch.tensor(E), g, torch.ones(1, 1))
            row.update({k: v == ti for k, v in pr.items()})
            with torch.no_grad():
                sc = po(torch.cat([torch.tensor(E), torch.ones(len(E), 1)], 1)).squeeze(-1).numpy()
            row["perobj"] = int(np.argmax(sc)) == ti
            row["tmpl_ex"] = int(np.argmax(E @ e_ex)) == ti
            row["tmpl_mean"] = int(np.argmax(E @ e_mean)) == ti
            gv = s["global"].astype(np.float64)
            slot_mf, t_mf = decode_slot(A @ gv, labels, N)
            row["mf"] = slot_mf == ti; row["mf_tid"] = f"docs/{t_mf}.txt" == w.target
            # OMP: N names + up to N distinct metas + 2 base + 5 dirs
            coef = omp(A, gv * len(s["objects"]) * np.sqrt(3.0), 2 * N + 7)
            slot_omp, t_omp = decode_slot(coef, labels, N)
            row["omp"] = slot_omp == ti; row["omp_tid"] = f"docs/{t_omp}.txt" == w.target
            out.write(json.dumps(row) + "\n")
    out.write(json.dumps(dict(kind="r3train", d=d, seed=seed, info=info, t_data=t1 - t0,
                              t_train=t2 - t1, t_eval=time.time() - t2)) + "\n")


# ------------------------------------------------------------------ R3 data-scaling check
def run_r3data(d, seed, Ngrid, eps, out, n_big, steps_big):
    """Slot heads only, with a 5x larger training pool and more steps (overfitting check)."""
    torch.manual_seed(1000 * d + seed + 17); np.random.seed(seed)
    P = NamedPerception(d)
    rng = random.Random(31 * seed + 7 * d + 3)   # first 20000 episodes = the main R3 pool
    G, Y, GN = [], [], []
    t0 = time.time()
    for _ in range(n_big):
        N = rng.randint(2, 60)
        w = NamedWorld.controlled_named(P, N, rng); s = w.snapshot()
        G.append(s["global"]); Y.append(1 + w.k); GN.append(P.name_vec(w.target))
    G = torch.tensor(np.stack(G)); Y = torch.tensor(Y); GN = torch.tensor(np.stack(GN))
    P._cache = {k: v for k, v in P._cache.items() if not k.startswith("C|")}
    t1 = time.time()
    heads, info = {}, {}
    net = FileArgNet(d, MAXF)
    info["slot_big5x"] = train_ce(net.parameters(), lambda idx: (net(G[idx]), Y[idx]), n_big, steps_big, 256)
    heads["slot_big5x"] = net
    GG = torch.cat([G, GN], 1)
    net = FileArgNet(2 * d, MAXF)
    info["slotg_big5x"] = train_ce(net.parameters(), lambda idx: (net(GG[idx]), Y[idx]), n_big, steps_big, 256)
    heads["slotg_big5x"] = net
    with torch.no_grad():
        info["train_acc"] = {"slot_big5x": float((heads["slot_big5x"](G[:4000]).argmax(1) == Y[:4000]).float().mean()),
                             "slotg_big5x": float((heads["slotg_big5x"](GG[:4000]).argmax(1) == Y[:4000]).float().mean())}
    t2 = time.time()
    erng = random.Random(9 * 10**6 + 997 * seed + d)   # same eval worlds as run_r3
    for N in Ngrid:
        for ep in range(eps):
            w = NamedWorld.controlled_named(P, N, erng); s = w.snapshot(); files = R.file_list(s)
            ti = files.index(w.target)
            g = torch.tensor(s["global"])[None]; gn = torch.tensor(P.name_vec(w.target))[None]
            row = dict(kind="r3data", d=d, seed=seed, N=N, ep=ep, tgt=ti, n_big=n_big, steps=steps_big)
            with torch.no_grad():
                row["slot_big5x"] = int(np.argmax(heads["slot_big5x"](g)[0].numpy()[:len(files)])) == ti
                row["slotg_big5x"] = int(np.argmax(heads["slotg_big5x"](torch.cat([g, gn], 1))[0].numpy()[:len(files)])) == ti
            out.write(json.dumps(row) + "\n")
    out.write(json.dumps(dict(kind="r3datatrain", d=d, seed=seed, info=info, t_data=t1 - t0, t_train=t2 - t1)) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["r2", "r3", "r3data"])
    ap.add_argument("--d", type=int, nargs="+", default=[32, 64, 128, 256])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--Ngrid", type=int, nargs="+", default=[2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60])
    ap.add_argument("--eps", type=int, default=50)
    ap.add_argument("--n_big", type=int, default=20000)
    ap.add_argument("--steps_big", type=int, default=6000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = open(a.out, "a")
    for seed in a.seeds:
        for d in a.d:
            t = time.time()
            if a.mode == "r2":
                run_r2(d, seed, a.Ngrid, a.eps, out)
            elif a.mode == "r3":
                run_r3(d, seed, a.Ngrid, a.eps, out, a.n_big, a.steps_big)
            else:
                run_r3data(d, seed, a.Ngrid, a.eps, out, a.n_big, a.steps_big)
            out.flush()
            print(f"{a.mode} d={d} seed={seed} {time.time()-t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
