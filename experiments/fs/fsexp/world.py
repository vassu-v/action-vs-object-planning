"""In-memory controlled-N filesystem world with two perception modes.

World layout (everything fixed except the docs/ distractors):
    dirs : docs, scripts, logs, tmp, data
    files: scripts/sum.py, data/numbers.txt,
           docs/summary_day1.txt   (the TARGET, fixed name and content)
           N-1 distractor docs/<word>.txt with names drawn without replacement
           from a fixed pool of random lowercase words and random content.
Distractor names interleave alphabetically with the target, so the target's
snapshot-local slot index (sorted order) is roughly uniform over 1..N.

Action semantics follow Core/env.py (READ/WRITE/REPLACE/CREATE/MOVE/RUN). RUN of
scripts/*.py writes logs/<stem>.log with fixed text (no subprocess).

Perception:
  emb="gauss" (fixed): every hashed string -> d i.i.d. N(0,1) entries drawn from a
      numpy Generator seeded by SHA-256(string). file = (z(content) + z(meta))/sqrt(2),
      meta = FILE|suffix|parent|len(content) (same metadata as Core/perception.py).
      dir = z(DIR|name|n_children). No tiling, no padding.
  emb="orig": Core/perception.py exactly (tiled 32-byte hashes in [0,1], 64+64
      concatenated, truncated/zero-padded to d).
Pooling: "mean" (default, as in the paper) or "max".
"""
import hashlib, random, string
from functools import lru_cache
import numpy as np

TARGET = "docs/summary_day1.txt"
TARGET_CONTENT = "SUMMARY\nmeeting at 3pm\n- buy milk\n- finish project\n"
DIRS = ["docs", "scripts", "logs", "tmp", "data"]
BASE_FILES = {"scripts/sum.py": "nums = [1, 2, 3, 4]\nprint(sum(nums))\n",
              "data/numbers.txt": "1,2,3,4\n"}

_pool_rng = random.Random(12345)
NAME_POOL = sorted({''.join(_pool_rng.choice(string.ascii_lowercase) for _ in range(6))
                    for _ in range(600)})
assert "summary_day1" not in NAME_POOL
# split the pool around the target's name so that the target's sorted position
# (its snapshot-local slot) can be drawn uniformly at random per episode
POOL_BEFORE = [n for n in NAME_POOL if n < "summary_day1"]
POOL_AFTER = [n for n in NAME_POOL if n > "summary_day1"]


def random_text(rng, n):
    return ''.join(rng.choice(string.ascii_lowercase + " ") for _ in range(n))


class Perception:
    def __init__(self, d, emb="gauss", pooling="mean"):
        self.d, self.emb, self.pooling = d, emb, pooling
        self._cache = {}

    def _z(self, text):
        v = self._cache.get(text)
        if v is None:
            h = hashlib.sha256(text.encode()).digest()
            if self.emb == "gauss":
                rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
                v = rng.standard_normal(self.d).astype(np.float32)
            else:  # orig: tile 32 bytes to 64, scale to [0,1]
                nums = np.frombuffer(h, dtype=np.uint8).astype(np.float32)
                v = (np.tile(nums, 3)[:64] / 255.0).astype(np.float32)
            self._cache[text] = v
        return v

    def _project(self, v):
        d = self.d
        if len(v) > d:
            return v[:d]
        if len(v) < d:
            return np.concatenate([v, np.zeros(d - len(v), dtype=np.float32)])
        return v

    def file_vec(self, path, content):
        suffix = "." + path.rsplit(".", 1)[-1] if "." in path.rsplit("/", 1)[-1] else ""
        parent = path.rsplit("/", 2)[-2] if "/" in path else ""
        meta = f"FILE|{suffix}|{parent}|{len(content)}"
        if self.emb == "gauss":
            return (self._z("C|" + content) + self._z("M|" + meta)) / np.sqrt(2.0)
        return self._project(np.concatenate([self._z(content), self._z(meta)]))

    def dir_vec(self, name, n_children):
        meta = f"DIR|{name}|{n_children}"
        if self.emb == "gauss":
            return self._z(meta)
        return self._project(self._z(meta))


class World:
    def __init__(self, perception):
        self.P = perception
        self.files = {}
        self.dirs = set()

    @classmethod
    def controlled(cls, perception, N, rng):
        w = cls(perception)
        w.dirs = set(DIRS)
        w.files = dict(BASE_FILES)
        w.files[TARGET] = TARGET_CONTENT
        k = rng.randint(0, N - 1)          # number of distractors sorted before the target
        names = rng.sample(POOL_BEFORE, k) + rng.sample(POOL_AFTER, N - 1 - k)
        for name in names:
            w.files[f"docs/{name}.txt"] = random_text(rng, rng.randint(10, 40)) + "\n"
        return w

    def copy(self):
        w = World(self.P); w.files = dict(self.files); w.dirs = set(self.dirs); return w

    # ---- perception ----
    def snapshot(self):
        objs = {}
        for d in sorted(self.dirs):
            n = sum(1 for f in self.files if f.rsplit("/", 1)[0] == d)
            objs[f"dir:{d}"] = np.asarray(self.P.dir_vec(d, n), dtype=np.float32)
        for f in sorted(self.files):
            objs[f"file:{f}"] = np.asarray(self.P.file_vec(f, self.files[f]), dtype=np.float32)
        M = np.stack(list(objs.values()))
        g = M.mean(0) if self.P.pooling == "mean" else M.max(0)
        return {"objects": objs, "global": g.astype(np.float32)}

    # ---- actions (Core/env.py semantics) ----
    def apply(self, action):
        t, a = action.type, action.args
        if t == "READ":
            return len(a) > 0 and a[0] in self.files
        if t == "WRITE" and len(a) > 1:
            p = a[0]
            if p.rsplit("/", 1)[0] not in self.dirs and "/" in p:
                self.dirs.add(p.rsplit("/", 1)[0])
            self.files[p] = self.files.get(p, "") + a[1]; return True
        if t == "REPLACE" and len(a) > 1:
            p = a[0]
            if "/" in p: self.dirs.add(p.rsplit("/", 1)[0])
            self.files[p] = a[1]; return True
        if t == "CREATE" and len(a) > 2:
            p = f"{a[0]}/{a[1]}"
            if p in self.files: return False
            self.dirs.add(a[0]); self.files[p] = a[2]; return True
        if t == "MOVE" and len(a) > 1:
            src, dst = a[0], a[1]
            if src not in self.files or dst in self.files: return False
            self.dirs.add(dst)
            new = f"{dst}/{src.rsplit('/', 1)[-1]}"
            if new in self.files: return False
            self.files[new] = self.files.pop(src); return True
        if t == "RUN" and len(a) > 0:
            p = a[0]
            if p in self.files and p.endswith(".py"):
                stem = p.rsplit("/", 1)[-1][:-3]
                out = "10\n" if stem == "sum" else ""
                self.dirs.add("logs")
                self.files[f"logs/{stem}.log"] = f"STDOUT:\n{out}\nSTDERR:\n\n"
                return True
            return False
        return False
