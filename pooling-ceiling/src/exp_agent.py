"""E5: closed-loop planning agent. N files with handles; episode goal = move 3 named files. If directory 0 (inbox) holds
>= max(1,N/8) files the correct action is FLUSH (an aggregate property), otherwise MOVE(handle of the current target).
A wrong handle or wrong action type is irreversible and ends the episode in failure. One state vector serves both heads."""
import sys, os, math, time; sys.path.insert(0, os.path.dirname(__file__))
import torch, torch.nn as nn, torch.nn.functional as F, pandas as pd
from torch.multiprocessing import get_context
import exp_trained as T
from exp_trained import K, V, scenes
NS = [2, 4, 8, 12, 16, 24, 32, 48]
class Agent(nn.Module):
    def __init__(s, arch, D, rho):
        super().__init__(); s.g = T.make(arch, D, rho); s.S = getattr(s.g, "S", 1)
        s.act = nn.Sequential(nn.Linear(D+1, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2)); s.z = None
        orig = T.noisy
    def forward(s, keys, x, goal):
        h = s.g(keys, x, goal); z = s.g.state.flatten(1)
        return h, s.act(torch.cat([z, z.new_full((len(z), 1), math.log(keys.shape[1]))], 1))
def need_flush(x): return (x == 0).sum(1) >= max(1, x.shape[1]//8)
def start(B, N, g):
    keys, x = scenes(B, N, g); m = max(1, N//8)
    # half the worlds start with an over-full inbox, half below threshold
    lo = torch.rand(B, generator=g) < .5; y = torch.randint(1, V, x.shape, generator=g)
    few = torch.rand(B, N, generator=g).argsort(1) < torch.randint(0, m, (B, 1), generator=g)
    many = torch.rand(B, N, generator=g).argsort(1) < m + torch.randint(0, m+1, (B, 1), generator=g)
    return keys, torch.where(torch.where(lo[:, None], few, many), 0, y)
def run(a):
    arch, D, rho, seed, steps = a; torch.set_num_threads(1); torch.set_flush_denormal(True); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed+7)
    m = Agent(arch, D, rho); B = 256; opt = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=0)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-2 if arch == "pool_iter" else 6e-3, total_steps=steps); ix = torch.arange(B)
    for i in range(steps):
        N = max(2, min(48, round(math.exp(torch.rand(1, generator=g).item()*math.log(48.49)))))
        keys, x = start(B, N, g); j = torch.randint(N, (B,), generator=g); h, ac = m(keys, x, keys[ix, j])
        loss = F.cross_entropy(h, x[ix, j]) + F.cross_entropy(ac, need_flush(x).long())
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step()
    m.eval(); out = []; B = 2048; ix = torch.arange(B)
    with torch.no_grad():
        for N in NS:
            keys, x = start(B, N, g); tg = torch.rand(B, N, generator=g).argsort(1)[:, :min(3, N)]; nT = tg.shape[1]
            prog = torch.zeros(B, dtype=torch.long); alive = torch.ones(B, dtype=torch.bool); pa = pn = ga = gn = mj = f0 = 0
            for t in range(12):
                live = alive & (prog < nT)
                if not live.any(): break
                j = tg[ix, prog.clamp(max=nT-1)]; h, ac = m(keys, x, keys[ix, j]); fl = need_flush(x); a_ = ac.argmax(1).bool(); hd = h.argmax(1)
                pa += (a_ == fl)[live].sum().item(); pn += live.sum().item(); mj += (~fl)[live].sum().item(); f0 = f0 or .5*((a_[fl]).float().mean().item()+(~a_[~fl]).float().mean().item()); mv = live & ~fl
                ga += (hd == x[ix, j])[mv].sum().item(); gn += mv.sum().item()
                bad = live & ((a_ != fl) | (~fl & (hd != x[ix, j]))); alive &= ~bad
                doF = live & fl & ~bad; x = torch.where(doF[:, None] & (x == 0), torch.randint(1, V, x.shape, generator=g), x)
                doM = live & ~fl & ~bad; x[ix[doM], j[doM]] = torch.randint(V, (int(doM.sum()),), generator=g); prog += doM.long()
            out.append(dict(arch=arch, D=D, rho=rho, seed=seed, N=N, plan=pa/pn, move_rate=mj/pn, plan_bal0=f0, ground=ga/max(gn, 1), success=(alive & (prog >= nT)).float().mean().item()))
    print(arch, seed, [(o["N"], round(o["plan"], 2), round(o["ground"], 2), round(o["success"], 2)) for o in out], flush=True); return out
if __name__ == "__main__":
    steps = 300 if "--quick" in sys.argv else 4000
    jobs = [(ar, 64, 100., s, steps) for s in range(1 if steps == 300 else 3) for ar in ("pool_linear", "pool_iter", "slots16", "add_mlp")]; rows = []
    with get_context("spawn").Pool(int(os.environ.get("P", "2"))) as p:
        for r in p.imap_unordered(run, jobs): rows += r
    if steps > 300: pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
