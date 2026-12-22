"""Random codes in the published threshold's own setting: as many handles as objects (V=N), no noise, d=128 (published N*=22)."""
import os, pandas as pd, numpy as np
from multiprocessing import Pool
from exp_codes import job, DATA
if __name__ == "__main__":
    with Pool(int(os.environ.get("P", "4"))) as p: A = pd.DataFrame(p.map(job, [(128, n, n, np.inf, s) for n in (16, 22, 28, 32, 36, 40) for s in range(3)], 1))
    A.to_csv(f"{DATA}/codes_vn.csv", index=False); print(A.groupby("N")[["mf", "amp"]].mean())
