"""E4: learned key->value grounding, d x N sweep. Five encoders, same decoder budget.
  mean_frozen  mean of frozen random object embeddings in R^d (the paper's setting)
  mean_learned same, but the R^d codes are trained (starts at mean_frozen, so it can only gain)
  slot_matched slot attention with d/8 slots of 8 dims: total memory = d floats
  slot_attn    slot_matched, but the query attends over the slots instead of an MLP reading them flattened
  slot_big     slot attention with N slots of d dims: memory grows with N (N*d floats)
  slot_split   slot attention with N slots of d/N dims: total memory = d floats, one slot per object possible
  mean_wide    mean pooling in 512 dims, then an MLP that compresses to R^d: memory d floats, no slots, but nonlinear compression like slot attention has
  mean_query   mean pooling into R^d, but the per-object map sees the query (still identity-agnostic)
Every scene is trained on Q queries at once (one for mean_query, which must re-encode per query), which gives fixed-memory encoders far more signal per step.
A first version (one query per scene, K=128, 4000 steps) was dropped: mean_learned scored below mean_frozen, i.e. it was undertrained."""
import json, sys, time, torch, torch.nn as nn, torch.nn.functional as F, multiprocessing as mp, os
K, V, Q = 32, 8, 8
def mlp(i, h, o): return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))
class Slot(nn.Module):
    def __init__(s, n, dim, h=64, it=3):
        super().__init__(); s.it, s.dim = it, dim
        s.init = nn.Parameter(torch.randn(1, n, dim)); s.k, s.v = nn.Linear(h, h, False), nn.Linear(h, h, False)
        s.q = nn.Linear(dim, h, False); s.gru = nn.GRUCell(h, dim); s.ni, s.ns = nn.LayerNorm(h), nn.LayerNorm(dim)
        s.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))
    def forward(s, x):
        x = s.ni(x); k, v = s.k(x), s.v(x); z = s.init.expand(x.shape[0], -1, -1)
        for _ in range(s.it):
            a = (s.q(s.ns(z)) @ k.transpose(1, 2) / k.shape[-1] ** .5).softmax(1) + 1e-8
            u = (a / a.sum(-1, keepdim=True)) @ v
            z = s.gru(u.flatten(0, 1), z.flatten(0, 1)).view_as(z); z = z + s.ff(z)
        return z
class Net(nn.Module):
    def __init__(s, enc, d, N, h=256):
        super().__init__(); s.enc = enc; s.qe = nn.Embedding(K, 64)
        if enc == "mean_frozen": s.register_buffer("E", torch.randn(K, V, d)); s.norm = nn.LayerNorm(d)
        elif enc == "mean_learned": s.E = nn.Parameter(torch.randn(K, V, d)); s.norm = nn.LayerNorm(d)
        elif enc in ("mean_wide", "mean_w80"):
            w, hh = (512, 256) if enc == "mean_wide" else (80, 80)      # mean_w80: same parameter count as slot_matched
            s.E = nn.Parameter(torch.randn(K, V, w)); s.n0 = nn.LayerNorm(w); s.cmp = mlp(w, hh, d); s.norm = nn.LayerNorm(d)
        else: s.E = nn.Parameter(torch.randn(K, V, 64))
        if enc == "mean_query": s.phi = mlp(128, h, d); s.norm = nn.LayerNorm(d)
        if enc.startswith("slot"):
            n, dim = {"slot_matched": (d // 8, 8), "slot_attn": (d // 8, 8), "slot_split": (N, d // N)}.get(enc, (N, d)); flat = enc not in ("slot_big", "slot_attn"); s.flat = flat
            s.slot = Slot(n, dim); s.sk, s.sq, s.sv = nn.Linear(dim, 64), nn.Linear(64, 64), nn.Linear(dim, h)
            s.dec = mlp((d if flat else h) + 64, h, V)
        else: s.dec = mlp(d + 64, h, V)
    def forward(s, k, v, q):
        qe = s.qe(q)
        n = q.shape[1]                                             # q: (B, Q)
        if s.enc in ("mean_frozen", "mean_learned"): z = s.norm(s.E[k, v].mean(1))
        elif s.enc in ("mean_wide", "mean_w80"): z = s.norm(s.cmp(s.n0(s.E[k, v].mean(1))))
        else:
            x = s.E[k, v]
            if s.enc == "mean_query":
                B, N, _ = x.shape
                z = s.norm(s.phi(torch.cat([x[:, None].expand(B, n, N, 64), qe[:, :, None].expand(B, n, N, 64)], -1)).mean(2))
            else:
                S = s.slot(x)
                if s.flat: z = S.flatten(1)      # decoder sees every float of the memory
                else: z = (s.sq(qe) @ s.sk(S).transpose(1, 2)).softmax(-1) @ s.sv(S)
        if z.dim() == 2: z = z[:, None].expand(-1, n, -1)
        return s.dec(torch.cat([z, qe], -1))
def batch(B, N, g):
    k = torch.rand(B, K, generator=g).topk(N, 1).indices; v = torch.randint(V, (B, N), generator=g)
    i = torch.randint(N, (B, Q), generator=g); return k, v, k.gather(1, i), v.gather(1, i)
def job(c):
    torch.set_num_threads(1); torch.manual_seed(c["seed"]); g = torch.Generator().manual_seed(1000 + c["seed"])
    n = Net(c["enc"], c["d"], c["N"]); T = c["steps"]; o = torch.optim.Adam(n.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(o, 2e-3, total_steps=T); t0 = time.time(); tail = []
    for i in range(T):
        k, v, q, y = batch(128, c["N"], g); m = 1 if c["enc"] == "mean_query" else Q; q, y = q[:, :m], y[:, :m]; l = F.cross_entropy(n(k, v, q).flatten(0, 1), y.flatten())
        o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(n.parameters(), 1.); o.step(); sch.step()
    n.eval(); torch.manual_seed(9); ge = torch.Generator().manual_seed(9)
    with torch.no_grad():
        a = sum((n(*(b := batch(256, c["N"], ge))[:3]).argmax(-1) == b[3]).float().mean().item() for _ in range(8)) / 8
    return dict(c, acc=a, loss=l.item(), secs=time.time() - t0)
if __name__ == "__main__":
    out = sys.argv[1]; seeds = range(int(sys.argv[2]) if len(sys.argv) > 2 else 3); steps = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
    key = lambda c: (c["enc"], c["d"], c["N"], c["seed"], c["steps"])
    done = {key(json.loads(l)) for l in open(out)} if os.path.exists(out) else set()
    J = [dict(enc=e, d=d, N=N, seed=s, steps=steps) for s in seeds for N in (4, 8, 16, 32) for d in (8, 16, 32, 64, 128)
         for e in ("mean_frozen", "mean_learned", "slot_matched", "slot_big", "mean_query") if not (e == "slot_big" and d not in (8, 16)) and not (e == "mean_query" and d not in (8, 128))]
    if len(sys.argv) > 4 and sys.argv[4] == "split":
        J = [dict(enc="slot_split", d=d, N=N, seed=s, steps=steps) for s in seeds for N in (4, 8, 16, 32) for d in (32, 64, 128) if d // N >= 2]
    if len(sys.argv) > 4 and sys.argv[4] == "long":   # undertraining check on the contested cells
        J = [c for c in J if c["d"] in (32, 64) and c["N"] == 16 and c["enc"] in ("mean_frozen", "mean_learned", "slot_matched")]
    if len(sys.argv) > 4 and sys.argv[4] == "longq":  # is mean_query's failure at N=32 a training failure?
        J = [c for c in J if c["N"] == 32 and c["enc"] == "mean_query"]
    if len(sys.argv) > 4 and sys.argv[4] == "wide":   # is the slot advantage due to slots, or to nonlinear compression?
        J = [dict(enc="mean_wide", d=d, N=16, seed=s, steps=steps) for s in seeds for d in (32, 64)]
    if len(sys.argv) > 4 and sys.argv[4] == "w80": J = [dict(enc="mean_w80", d=d, N=16, seed=s, steps=steps) for s in seeds for d in (32, 64)]
    if len(sys.argv) > 4 and sys.argv[4] == "attn": J = [dict(enc="slot_attn", d=d, N=16, seed=s, steps=steps) for s in seeds for d in (32, 64, 128)]
    if len(sys.argv) > 4 and sys.argv[4] == "slotlong": J = [dict(enc="slot_matched", d=d, N=16, seed=s, steps=steps) for s in seeds for d in (32, 64)]
    J = [c for c in J if key(c) not in done]
    with mp.Pool(4) as p, open(out, "a") as f:
        for r in p.imap_unordered(job, J): f.write(json.dumps(r) + "\n"); f.flush()
