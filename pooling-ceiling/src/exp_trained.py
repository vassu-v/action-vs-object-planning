"""E2: end-to-end trained grounding agents. A scene has N of K named objects, each with a handle v in [V].
Goal = object name; output = its handle. Everything (codebook, decoder) is learned. State width D is EQUAL across models.
Usage: exp_trained.py OUT.csv [--quick]"""
import os, sys, time, itertools, math
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.multiprocessing import get_context
K, V = 64, 16

def scenes(B, N, g):
    keys = torch.rand(B, K, generator=g).argsort(1)[:, :N]
    return keys, torch.randint(V, (B, N), generator=g)

def noisy(z, rho):                       # unit-power state, then channel noise of variance 1/rho
    z = z/z.pow(2).mean(tuple(range(1, z.dim())), keepdim=True).add(1e-8).sqrt()
    return z if math.isinf(rho) else z + torch.randn_like(z)/math.sqrt(rho)

class Pool(nn.Module):
    """mean-pooled state of width D with a choice of readout"""
    def __init__(s, D, rho, readout, additive=False, op="mean"):
        super().__init__(); s.D, s.rho, s.readout, s.op, s.additive = D, rho, readout, op, additive
        s.E = nn.Parameter(torch.randn(K, V, D)) if not additive else None
        if additive: s.a, s.b = nn.Parameter(torch.randn(K, D)), nn.Parameter(torch.randn(V, D))
        H = 512
        if readout == "mlp": s.q = nn.Embedding(K, 128); s.net = nn.Sequential(nn.Linear(D+129, H), nn.GELU(), nn.Linear(H, H), nn.GELU(), nn.Linear(H, H), nn.GELU(), nn.Linear(H, V))
        if readout == "linear": s.W = nn.Parameter(torch.randn(K, V, D)/D**.5); s.bias = nn.Parameter(torch.zeros(K, V))
        if readout == "iter": s.T = 5; s.lt = nn.Parameter(torch.zeros(s.T)); s.damp = nn.Parameter(torch.zeros(s.T)); s.ons = nn.Parameter(torch.zeros(s.T)); s.null = nn.Parameter(torch.zeros(s.T)); s.scale = nn.Parameter(torch.zeros(1))
    def code(s): return s.E if not s.additive else s.a[:, None]+s.b[None]
    def forward(s, keys, x, goal):
        C = s.code(); e = getattr(s, 'E0', C)[keys, x]; N = keys.shape[1]
        z = noisy(e.mean(1) if s.op == "mean" else e.amax(1), s.rho); s.state = z
        if s.readout == "mlp": return s.net(torch.cat([z, s.q(goal), z.new_full((len(z), 1), math.log(N))], -1))
        if s.readout == "linear": return torch.einsum('bvd,bd->bv', s.W[goal], z)+s.bias[goal]
        # unrolled soft interference cancellation: attend over the learned codebook, subtract, repeat
        A = F.normalize(C, dim=-1).reshape(K*V, s.D); y = z*math.sqrt(N/s.D)*s.scale.exp(); r = y; b = y.new_zeros(len(y), K*V)
        for t in range(s.T):
            u = b + r@A.T
            tau = r.pow(2).mean(1, keepdim=True)*s.lt[t].exp()+1e-4
            lg = (u/tau - .5/tau).view(-1, K, V); nul = (math.log((K-N)/N*V+1e-3)+s.null[t]).expand(len(y), K, 1)
            p = torch.cat([lg, nul], -1).softmax(-1)[..., :V].reshape(-1, K*V)
            ons = r/s.D/tau*(p*(1-p)).sum(1, keepdim=True)*s.ons[t].exp()
            b = p; r = y - b@A + ons
        u = (b + r@A.T).view(-1, K, V)
        return u[torch.arange(len(y)), goal]/(r.pow(2).mean(1, keepdim=True)+1e-4)

class Slots(nn.Module):
    """S slots, width D/S each. Oracle routing: round-robin (load ceil(N/S)) and the reader is told the slot."""
    def __init__(s, D, rho, S):
        super().__init__(); s.S, s.ds, s.rho = S, D//S, rho
        s.E = nn.Parameter(torch.randn(K, V, s.ds)); s.W = nn.Parameter(torch.randn(K, V, s.ds)/s.ds**.5); s.bias = nn.Parameter(torch.zeros(K, V))
    def forward(s, keys, x, goal):
        B, N = keys.shape; slot = torch.arange(N) % s.S
        z = torch.zeros(B, s.S, s.ds).index_add(1, slot, s.E[keys, x])
        z = z/z.pow(2).mean(-1, keepdim=True).add(1e-8).sqrt()
        if not math.isinf(s.rho): z = z + torch.randn_like(z)/math.sqrt(s.rho)
        s.state = z; zt = z[torch.arange(B), slot[(keys == goal[:, None]).float().argmax(1)]]
        return torch.einsum('bvd,bd->bv', s.W[goal], zt)+s.bias[goal]

class SlotAttention(nn.Module):
    """Locatello et al. (2020) encoder with S learned-init slots written to a state of S x ds; goal-query attention reader."""
    def __init__(s, D, rho, S, wide, H=128):
        super().__init__(); s.S, s.rho = S, rho; s.ds = D if wide else D//S; s.H = H
        s.key, s.val = nn.Embedding(K, H), nn.Embedding(V, H); s.enc = nn.Sequential(nn.Linear(2*H, H), nn.GELU(), nn.Linear(H, H))
        s.init = nn.Parameter(torch.randn(S, H)); s.k, s.v, s.qq = (nn.Linear(H, H, bias=False) for _ in range(3)); s.gru = nn.GRUCell(H, H)
        s.n1, s.n2, s.n3 = nn.LayerNorm(H), nn.LayerNorm(H), nn.LayerNorm(H); s.mlp = nn.Sequential(nn.Linear(H, H), nn.GELU(), nn.Linear(H, H))
        s.down = nn.Linear(H, s.ds); s.up = nn.Sequential(nn.Linear(s.ds, H), nn.GELU(), nn.Linear(H, H)); s.pos = nn.Parameter(torch.randn(S, H)*.1)
        s.gq = nn.Embedding(K, H); s.rv = nn.Linear(H, H); s.out = nn.Sequential(nn.Linear(2*H, 256), nn.GELU(), nn.Linear(256, V))
    def forward(s, keys, x, goal):
        B = len(keys); h = s.n1(s.enc(torch.cat([s.key(keys), s.val(x)], -1))); k, v = s.k(h), s.v(h); sl = s.init.expand(B, -1, -1)
        for _ in range(3):
            at = (s.qq(s.n2(sl))@k.transpose(1, 2)/s.H**.5).softmax(1)+1e-8; at = at/at.sum(-1, keepdim=True)
            sl = s.gru((at@v).reshape(-1, s.H), sl.reshape(-1, s.H)).view(B, s.S, s.H); sl = sl + s.mlp(s.n3(sl))
        u = s.up(noisy(s.down(sl), s.rho))+s.pos; q = s.gq(goal)
        w = (u@q[..., None]/s.H**.5).softmax(1); return s.out(torch.cat([(w*s.rv(u)).sum(1), q], -1))

def make(arch, D, rho):
    if arch.startswith("saw"): return SlotAttention(D, rho, int(arch[3:]), True)
    if arch.startswith("sa"): return SlotAttention(D, rho, int(arch[2:]), False)
    if arch.startswith("slots"): return Slots(D, rho, int(arch[5:]))
    return dict(pool_linear=lambda: Pool(D, rho, "linear"), pool_mlp=lambda: Pool(D, rho, "mlp"), pool_iter=lambda: Pool(D, rho, "iter"),
                add_mlp=lambda: Pool(D, rho, "mlp", additive=True), max_mlp=lambda: Pool(D, rho, "mlp", op="max"))[arch]()

def run(a):
    arch, D, rho, seed, steps, Ns = a; torch.set_num_threads(1); torch.set_flush_denormal(True); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed+7)
    m = make(arch, D, rho); B = 256
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3 if arch.startswith("sa") else 1e-2 if arch == "pool_iter" else 6e-3, total_steps=steps)
    t0 = time.time(); Nmax = max(Ns)
    for i in range(steps):
        N = int(round(math.exp(torch.rand(1, generator=g).item()*math.log(Nmax+.49)))); N = max(1, min(N, Nmax))
        keys, x = scenes(B, N, g); j = torch.randint(N, (B,), generator=g); ix = torch.arange(B)
        loss = F.cross_entropy(m(keys, x, keys[ix, j]), x[ix, j])
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step()
    out = []; m.eval()
    with torch.no_grad():
        for N in Ns:
            ok = n = 0
            for _ in range(16):
                keys, x = scenes(512, N, g); j = torch.randint(N, (512,), generator=g); ix = torch.arange(512)
                ok += (m(keys, x, keys[ix, j]).argmax(1) == x[ix, j]).sum().item(); n += 512
            out.append(dict(arch=arch, D=D, rho=rho, seed=seed, N=N, acc=ok/n, steps=steps, sec=time.time()-t0))
    print(arch, D, rho, seed, [round(o["acc"], 2) for o in out], round(time.time()-t0), flush=True)
    return out
NS = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48]
if __name__ == "__main__":
    if "--quick" in sys.argv:
        for ar in ("pool_linear", "pool_mlp", "pool_iter", "add_mlp", "max_mlp", "slots4", "slots16", "sa4", "sa16", "saw16"): run((ar, 64, 100., 0, 1000, NS))
        sys.exit()
    archs = ["pool_linear", "pool_iter", "pool_mlp", "slots4", "slots16", "add_mlp", "max_mlp"]
    jobs = [(ar, D, rho, s, 4000, NS) for s in range(3) for ar in archs for D in (32, 64, 128) for rho in (10., 100.)]
    if "--sa" in sys.argv: jobs = [(ar, 64, 100., s, 8000, NS) for s in range(3) for ar in ("sa4", "sa16", "saw16")]
    rows = pd.read_csv(sys.argv[1]).to_dict('records') if os.path.exists(sys.argv[1]) else []   # resume
    done = {(r['arch'], r['D'], r['rho'], r['seed']) for r in rows}; jobs = [j for j in jobs if j[:4] not in done]; print(len(jobs), 'jobs left', flush=True)
    with get_context("spawn").Pool(int(os.environ.get("P", "4"))) as p:
        for r in p.imap_unordered(run, jobs): rows += r; pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
