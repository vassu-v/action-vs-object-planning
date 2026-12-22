"""Controls for the trained grid: (a) iterative readout INSIDE routed slots; (b) iterative readout that must estimate N from the state;
(c) learning-rate sweep for the pooled readouts. Resumable. Usage: exp_controls.py OUT.csv"""
import sys, os, math, time, torch, torch.nn as nn, torch.nn.functional as F, pandas as pd; sys.path.insert(0, os.path.dirname(__file__))
from torch.multiprocessing import get_context
import exp_trained as T
K, V = T.K, T.V
def decode(m, z, n, C, goal, here=None):
    """same soft cancellation as exp_trained.Pool('iter'), with a per-sample load n (B x 1)"""
    D = C.shape[-1]; A = F.normalize(C, dim=-1).reshape(K*V, D); y = z*(n/D).sqrt()*m.scale.exp(); r = y; b = y.new_zeros(len(y), K*V)
    for t in range(m.T):
        u = b + r@A.T; tau = r.pow(2).mean(1, keepdim=True)*m.lt[t].exp()+1e-4
        lg = (u/tau-.5/tau).view(-1, K, V); nul = (((K-n)/n*V+1e-3).log()+m.null[t])[:, None].expand(-1, K, 1)
        if here is not None: lg = lg.masked_fill(~here[..., None], -1e4); nul = nul.masked_fill(here[..., None], -1e4)   # told which names are present
        p = torch.cat([lg, nul], -1).softmax(-1)[..., :V].reshape(-1, K*V); ons = r/D/tau*(p*(1-p)).sum(1, keepdim=True)*m.ons[t].exp()
        b = p; r = y-b@A+ons
    return (b+r@A.T).view(-1, K, V)[torch.arange(len(y)), goal]/(r.pow(2).mean(1, keepdim=True)+1e-4)
class Base(nn.Module):
    def __init__(s, D, rho):
        super().__init__(); s.rho, s.T = rho, 5; s.E = nn.Parameter(torch.randn(K, V, D))
        for n in ("lt", "ons", "null"): setattr(s, n, nn.Parameter(torch.zeros(s.T)))
        s.scale = nn.Parameter(torch.zeros(1))
class SlotIter(Base):
    def __init__(s, D, rho, S): super().__init__(D//S, rho); s.S, s.ds = S, D//S
    def forward(s, keys, x, goal):
        B, N = keys.shape; slot = torch.arange(N) % s.S; load = torch.bincount(slot, minlength=s.S).float()
        z = torch.zeros(B, s.S, s.ds).index_add(1, slot, s.E[keys, x]); z = z/z.pow(2).mean(-1, keepdim=True).add(1e-8).sqrt(); z = z+torch.randn_like(z)/math.sqrt(s.rho)
        q = slot[(keys == goal[:, None]).float().argmax(1)]; return decode(s, z[torch.arange(B), q], load[q][:, None], s.E, goal)
class IterNoN(Base):
    def __init__(s, D, rho): super().__init__(D, rho); s.est = nn.Sequential(nn.Linear(D, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 1))
    def forward(s, keys, x, goal):
        z = T.noisy(s.E[keys, x].mean(1), s.rho); return decode(s, z, 1+47*s.est(z).sigmoid(), s.E, goal)
def present(keys, member=None):
    h = torch.zeros(len(keys), K, dtype=torch.long); return h.scatter_add(1, keys, torch.ones_like(keys) if member is None else member.long()) > 0
class IterA(Base):                        # pooled state; decoder told the set A
    def forward(s, keys, x, goal):
        B, N = keys.shape; return decode(s, T.noisy(s.E[keys, x].mean(1), s.rho), torch.full((B, 1), float(N)), s.E, goal, present(keys))
class SlotIterA(SlotIter):                # routed slots; decoder told which names share the goal's slot
    def forward(s, keys, x, goal):
        B, N = keys.shape; slot = torch.arange(N) % s.S; load = torch.bincount(slot, minlength=s.S).float()
        z = torch.zeros(B, s.S, s.ds).index_add(1, slot, s.E[keys, x]); z = z/z.pow(2).mean(-1, keepdim=True).add(1e-8).sqrt(); z = z+torch.randn_like(z)/math.sqrt(s.rho)
        q = slot[(keys == goal[:, None]).float().argmax(1)]; return decode(s, z[torch.arange(B), q], load[q][:, None], s.E, goal, present(keys, slot[None] == q[:, None]))
def make(arch, D, rho):
    if arch == "iterA": return IterA(D, rho)
    if arch == "slotiterA16": return SlotIterA(D, rho, 16)
    if arch.startswith("slotiter"): return SlotIter(D, rho, int(arch[8:]))
    if arch == "iter_noN": return IterNoN(D, rho)
    return T.make(arch, D, rho)
def run(a):
    arch, D, seed, lr = a; torch.set_num_threads(1); torch.set_flush_denormal(True); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed+7); steps = 4000
    m = make(arch, D, 100.); opt = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=0); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps); ix = torch.arange(256); t0 = time.time()
    for _ in range(steps):
        N = max(1, min(48, round(math.exp(torch.rand(1, generator=g).item()*math.log(48.49))))); keys, x = T.scenes(256, N, g); j = torch.randint(N, (256,), generator=g)
        loss = F.cross_entropy(m(keys, x, keys[ix, j]), x[ix, j]); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step()
    out = []; ix = torch.arange(4096)
    with torch.no_grad():
        for N in (1, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48):
            keys, x = T.scenes(4096, N, g); j = torch.randint(N, (4096,), generator=g); out.append(dict(arch=arch, D=D, lr=lr, seed=seed, N=N, acc=(m(keys, x, keys[ix, j]).argmax(1) == x[ix, j]).float().mean().item()))
    print(arch, D, lr, seed, [round(o["acc"], 2) for o in out], round(time.time()-t0), flush=True); return out
if __name__ == "__main__":
    J = [(ar, D, s, 1e-2) for s in range(3) for D in (64, 128) for ar in ("slotiter16", "slotiter4", "iter_noN")]
    J += [(ar, 64, 0, lr) for ar, L in (("pool_mlp", (3e-4, 1e-3, 3e-3)), ("pool_linear", (2e-3, 2e-2, 5e-2)), ("pool_iter", (3e-3, 3e-2))) for lr in L]
    J += [(ar, D, s, 1e-2) for s in range(3) for D in (64, 128) for ar in ("iterA", "slotiterA16")]
    f = sys.argv[1]; rows = pd.read_csv(f).to_dict("records") if os.path.exists(f) else []; done = {(r["arch"], r["D"], r["seed"], r["lr"]) for r in rows}
    with get_context("spawn").Pool(int(os.environ.get("P", "3"))) as p:
        for r in p.imap_unordered(run, [j for j in J if j not in done]): rows += r; pd.DataFrame(rows).to_csv(f, index=False)
