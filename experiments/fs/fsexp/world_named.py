"""R3 world (review round 1, item 7): file NAMES enter the embedding, and the target
varies across episodes.

Differences from world.py (everything else, incl. action semantics, is inherited):
  * file vector = (z(C|content) + z(M|meta) + z(P|path)) / sqrt(3): the path (name)
    is now part of every file embedding, so the set of names present, and hence
    the target's sorted slot, is a deterministic function of the snapshot.
  * The target is NOT fixed. Each episode draws its name from a pool T of 40
    "target names" that is disjoint from the distractor pool D (the 600-name pool of
    world.py). Content is random for every docs file, target included (same length
    distribution, so meta = FILE|.txt|docs|len carries no target information).
    What makes a file the target is only that its name belongs to T. Because T and D
    are disjoint, the target's identity is recoverable from the mean-pooled vector
    by decoding which T-name is present; pairing information (which content goes with
    which name) is never needed. This avoids the binding problem of a sum
    (a "marker" attribute added to the target would be unrecoverable after pooling).
  * The target's slot (1 + number of distractors sorted before it) is uniform over
    1..N, as in world.py: k ~ U{0..N-1} distractors are drawn from the D-names
    sorted before the target's name and N-1-k from those after it. T only contains
    names with >= 60 D-names on each side, so every N <= 60 is feasible.
  * A zero-parameter template <e_i, e_target(exemplar)> no longer works: target
    embeddings share no component across episodes except through the 40-name pool
    (expected cosine between two targets is about 1/40 * 1/3).
"""
import random, string
import numpy as np
from world import World, Perception, DIRS, BASE_FILES, NAME_POOL, random_text

_trng = random.Random(777)
_cands = sorted({''.join(_trng.choice(string.ascii_lowercase) for _ in range(6)) for _ in range(400)}
                - set(NAME_POOL))
_D = NAME_POOL


def _n_before(t):
    return sum(1 for n in _D if n < t)


T_POOL = [t for t in _cands if 60 <= _n_before(t) <= len(_D) - 60]
_trng.shuffle(T_POOL)
T_POOL = sorted(T_POOL[:40])
assert len(T_POOL) == 40
D_POOL = list(_D)


class NamedPerception(Perception):
    def file_vec(self, path, content):
        assert self.emb == "gauss"
        suffix = "." + path.rsplit(".", 1)[-1] if "." in path.rsplit("/", 1)[-1] else ""
        parent = path.rsplit("/", 2)[-2] if "/" in path else ""
        meta = f"FILE|{suffix}|{parent}|{len(content)}"
        return (self._z("C|" + content) + self._z("M|" + meta) + self._z("P|" + path)) / np.sqrt(3.0)

    def name_vec(self, path):
        return self._z("P|" + path)


class NamedWorld(World):
    @classmethod
    def controlled_named(cls, perception, N, rng):
        w = cls(perception)
        w.dirs = set(DIRS)
        w.files = dict(BASE_FILES)
        t = rng.choice(T_POOL)
        before = [n for n in D_POOL if n < t]
        after = [n for n in D_POOL if n > t]
        k = rng.randint(0, N - 1)
        names = rng.sample(before, k) + rng.sample(after, N - 1 - k)
        w.target = f"docs/{t}.txt"
        w.files[w.target] = random_text(rng, rng.randint(10, 40)) + "\n"
        for name in names:
            w.files[f"docs/{name}.txt"] = random_text(rng, rng.randint(10, 40)) + "\n"
        w.k = k
        return w
