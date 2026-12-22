"""Pure numerical probe of the paper's bound d/(2(N-1)) = log N, independent of any agent.

The bound describes reading set membership out of a mean of N random d-dim vectors
with an inner-product test and a union bound over N alternatives. We simulate the
two textbook versions with the SHA-seeded Gaussian embeddings ("gauss") and with the
original tiled [0,1] hashes ("orig", centred and uncentred):

  member : g = mean of N pooled vectors; candidates = 1 pooled vector + N-1 fresh ones;
           pick argmax <c, g>.  Correct if the pooled one wins.
  absent : N candidates; g = mean of N-1 of them; pick argmin <c, g>. Correct if the
           left-out one is picked.

Output: results/probe_superposition.csv (d, N, kind, emb, acc over 2000 trials).
"""
import csv, hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(0)


def draw(emb, n, d):
    if emb == "gauss":
        return rng.standard_normal((n, d))
    # orig: bytes of SHA-256 tiled 32->64, /255, truncated/zero-padded to d
    out = np.zeros((n, d))
    for i in range(n):
        h = hashlib.sha256(rng.bytes(16)).digest()
        v = np.tile(np.frombuffer(h, dtype=np.uint8) / 255.0, 3)[:64]
        h2 = hashlib.sha256(rng.bytes(16)).digest()
        v2 = np.tile(np.frombuffer(h2, dtype=np.uint8) / 255.0, 3)[:64]
        vv = np.concatenate([v, v2])
        vv = vv[:d] if d <= 128 else np.concatenate([vv, np.zeros(d - 128)])
        out[i] = vv
    if emb == "orig_centered":
        out[:, :min(d, 128)] -= 0.5
    return out


rows = []
for emb in ["gauss", "orig", "orig_centered"]:
    for d in [32, 64, 128, 256]:
        for N in [2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100]:
            T = 2000 if emb == "gauss" else 200
            ok_m = ok_a = 0
            for _ in range(T):
                X = draw("orig_centered" if emb == "orig_centered" else emb, 2 * N - 1, d)
                pooled, fresh = X[:N], X[N:]
                g = pooled.mean(0)
                cands = np.vstack([pooled[:1], fresh])
                ok_m += int(np.argmax(cands @ g) == 0)
                ga = pooled[1:].mean(0) if N > 1 else np.zeros(d)
                ok_a += int(np.argmin(pooled @ ga) == 0)
            rows.append((emb, d, N, "member", ok_m / T))
            rows.append((emb, d, N, "absent", ok_a / T))
        print(emb, d, "done", flush=True)

out = HERE / "results" / "probe_superposition.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["emb", "d", "N", "kind", "acc"]); w.writerows(rows)
