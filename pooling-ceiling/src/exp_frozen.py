"""E2b: train codebook + linear readout; FREEZE the codebook (hence the pooled state); fit a fresh linear and an iterative readout on it.
The iterative readout starts from the frozen codes and may adapt its own copy. Same states, same data stream."""
import sys, os, math, torch, torch.nn as nn, torch.nn.functional as F, pandas as pd; sys.path.insert(0, os.path.dirname(__file__))
from torch.multiprocessing import get_context
import exp_trained as T
NS = [1, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48]
def fit(m, dec_params, enc, steps, seed, lr):
    g = torch.Generator().manual_seed(seed); opt = torch.optim.AdamW(dec_params, lr, weight_decay=0); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps); ix = torch.arange(256)
    for _ in range(steps):
        N = max(1, min(48, round(math.exp(torch.rand(1, generator=g).item()*math.log(48.49))))); keys, x = T.scenes(256, N, g); j = torch.randint(N, (256,), generator=g)
        loss = F.cross_entropy(m(keys, x, keys[ix, j]), x[ix, j]); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(dec_params, 1.); opt.step(); sch.step()
def acc(m, seed, N):
    g = torch.Generator().manual_seed(seed+999); ix = torch.arange(4096); keys, x = T.scenes(4096, N, g); j = torch.randint(N, (4096,), generator=g)
    with torch.no_grad(): return (m(keys, x, keys[ix, j]).argmax(1) == x[ix, j]).float().mean().item()
class Iter(T.Pool):                       # encoder codes E0 frozen; decoder dictionary s.E trainable
    def __init__(s, E0, D, rho): super().__init__(D, rho, "iter"); s.E0 = E0; s.E = nn.Parameter(E0.clone())
def run(a):
    D, seed = a; torch.set_num_threads(1); torch.set_flush_denormal(True); torch.manual_seed(seed)
    b = T.make("pool_linear", D, 100.); fit(b, list(b.parameters()), None, 4000, seed, 6e-3); E0 = b.E.detach().clone(); out = []
    b2 = T.make("pool_linear", D, 100.); b2.E = nn.Parameter(E0.clone(), requires_grad=False); fit(b2, [b2.W, b2.bias], None, 4000, seed+50, 6e-3)
    it = Iter(E0, D, 100.); fit(it, [p for p in it.parameters()], None, 2000, seed+50, 3e-3)
    import exp_controls as C
    class NoN(C.IterNoN):                 # frozen states, own trainable codebook copy, N estimated from the state
        def __init__(s): super().__init__(D, 100.); s.E0 = E0; s.E = nn.Parameter(E0.clone())
        def forward(s, keys, x, goal): z = T.noisy(s.E0[keys, x].mean(1), s.rho); return C.decode(s, z, 1+47*s.est(z).sigmoid(), s.E, goal)
    nn_ = NoN(); fit(nn_, list(nn_.parameters()), None, 2000, seed+50, 3e-3)
    for n, m in (("joint_linear", b), ("frozen_linear", b2), ("frozen_iter", it), ("frozen_iter_noN", nn_)):
        A = [acc(m, seed, N) for N in NS]; print(D, seed, n, [round(q, 2) for q in A], flush=True); out += [dict(D=D, seed=seed, model=n, N=N, acc=q) for N, q in zip(NS, A)]
    return out
if __name__ == "__main__":
    with get_context("spawn").Pool(int(os.environ.get("P", "2"))) as p: rows = sum(p.imap_unordered(run, [(D, s) for s in range(3) for D in (64, 128)]), [])
    pd.DataFrame(rows).to_csv(os.path.dirname(os.path.abspath(__file__))+"/../data/frozen.csv", index=False)
