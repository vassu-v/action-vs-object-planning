"""Why the named filesystem world is harder than the matched synthetic setup.
(1) coherence of the known-name dictionary vs an iid Gaussian matrix of the same shape;
(2) coherence of the full OMP dictionary (names + metadata + dir atoms);
(3) energy decomposition of the pooled vector, and the effective post-pooling noise level
    sigma_n/sigma in the synthetic run_noise.py convention (z = mean of N codewords + noise).
"""
import sys, random
from pathlib import Path
FS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FS / "orig")); sys.path.insert(0, str(FS / "fsexp"))
import numpy as np
from world_named import NamedWorld, NamedPerception, T_POOL, D_POOL
from r3 import decoder_dict


def coh(A):
    U = A / np.linalg.norm(A, axis=1, keepdims=True); G = np.abs(U @ U.T); np.fill_diagonal(G, 0)
    return G.max(), G.sum() / (len(A) * (len(A) - 1))


rng0 = np.random.default_rng(0)
print("d | names max|cos| mean|cos| | iid Gauss same shape | full dict M, max|cos| | dir-atom max|cos|")
for d in (64, 128, 256, 512):
    P = NamedPerception(d)
    Nm = np.stack([P.name_vec(f"docs/{n}.txt") for n in list(D_POOL) + list(T_POOL)]).astype(np.float64)
    A, labels = decoder_dict(P)
    Gs = rng0.standard_normal(Nm.shape)
    dirs = np.array([lab[0] == "x" and isinstance(lab[1], str) and lab[1].startswith("docs") for lab in labels])
    print(d, "|", "%.3f %.4f" % coh(Nm), "|", "%.3f %.4f" % coh(Gs), "|", len(A), "%.3f" % coh(A)[0],
          "|", "%.3f" % coh(A[dirs])[0], "| sqrt(2lnM/d)=%.3f" % np.sqrt(2 * np.log(len(A)) / d))

print("\nenergy shares of the pooled vector (d=256, 200 worlds per N) and effective sigma_n/sigma")
d = 256; P = NamedPerception(d); rng = random.Random(5)
for N in (2, 4, 10, 20, 40, 60):
    sh = np.zeros(4); eff = []; nmeta = []
    for _ in range(200):
        w = NamedWorld.controlled_named(P, N, rng); s = w.snapshot(); n_obj = len(s["objects"])
        name = np.zeros(d); cont = np.zeros(d); meta = np.zeros(d); rest = np.zeros(d); metas = set()
        for k, v in s["objects"].items():
            f = k[5:]
            if k.startswith("file:docs/"):
                c = w.files[f]; m = f"FILE|.txt|docs|{len(c)}"; metas.add(m)
                name += P._z("P|" + f) / np.sqrt(3); cont += P._z("C|" + c) / np.sqrt(3); meta += P._z("M|" + m) / np.sqrt(3)
            else:
                rest += v
        tot = name + cont + meta + rest
        assert np.allclose(tot / n_obj, s["global"], atol=1e-4)
        e = np.array([name @ name, cont @ cont, meta @ meta, rest @ rest]); sh += e / e.sum()
        # synthetic convention: rescale so present names enter as (1/N) sum c_i, c_i ~ N(0, I)
        eff.append(np.std(cont * np.sqrt(3) / N)); nmeta.append(len(metas))
    sh /= 200
    print(f"N={N:2d}: names {sh[0]:.2f} content {sh[1]:.2f} meta {sh[2]:.2f} base+dirs {sh[3]:.2f} | "
          f"effective sigma_n/sigma (content only) = {np.mean(eff):.2f} (1/sqrt(N) = {1/np.sqrt(N):.2f}) | distinct meta atoms {np.mean(nmeta):.1f}"
          f" | sparsity OMP must resolve ~ {N + np.mean(nmeta) + 7:.0f}")
