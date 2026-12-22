"""Clean-room, in-memory rebuild of the filesystem agent (no imports from Core/ or Models/).

Semantics follow the published code; the knobs let us change one thing at a time:
  rep        'mean'  : mean-pooled hash embedding (paper)
             'full'  : no pooling; every known object keeps its own slot (lossless control)
             'none'  : the state vector is all zeros (state-blind control)
             For 'full' only the selection heads get the slots. The world model stays on the mean-pooled state, because the
             planner scores ||predicted change|| and that scale would otherwise differ between arms.
  extra      number of never-used distractor files added to the dense world (-1: trim it to task-relevant objects)
  goal_heads False   : policy/file/dir/effect heads never see the goal (paper)
             True    : the goal one-hot is appended to the heads' input
  d          embedding size, produced exactly as the OBJECT_DIM patch does (truncate / zero-pad)
"""
import hashlib, random
from functools import lru_cache
import numpy as np, torch, torch.nn as nn

ACTIONS = ["READ", "WRITE", "REPLACE", "CREATE", "MOVE", "RUN"]
STD_DIRS = ["docs", "scripts", "data", "logs", "tmp"]
STD = {"docs/notes.txt": "meeting at 3pm\n", "docs/todo.txt": "- buy milk\n- finish project\n",
       "scripts/sum.py": "nums = [1, 2, 3, 4]\nprint(sum(nums))\n", "data/numbers.txt": "1,2,3,4\n"}
DENSE_DIRS = STD_DIRS + ["src", "include", "bin", "config", "tests", "web", "assets"]
DENSE = dict(STD, **{
 "src/main.py": "import utils\nprint('main')\n", "src/utils.py": "def helper(): pass\n",
 "src/script.js": "console.log('hello');\n", "src/index.html": "<html><body>Hello</body></html>\n",
 "include/header.h": "#ifndef HEADER_H\n#define HEADER_H\n#endif\n", "include/defs.h": "#define MAX 100\n",
 "bin/app.exe": "BINARY_CONTENT\n", "bin/script.sh": "#!/bin/bash\necho hello\n",
 "data/dataset.csv": "id,value\n1,100\n2,200\n", "data/params.json": "{\"timeout\": 100}\n",
 "data/image.png": "BINARY_IMAGE_DATA\n", "logs/server.log": "Server started at 10:00\n",
 "logs/error.log": "Error on line 55\n", "logs/access.log": "127.0.0.1 - - [10/Jan/2026:10:00:00]\n",
 "docs/readme.md": "# Project Title\nDescription here.\n", "docs/setup.txt": "1. Install\n2. Run\n",
 "config/settings.yaml": "version: 1.0\n", "config/env.prod": "DEBUG=False\n",
 "tests/test_main.py": "assert True\n", "tests/test_utils.py": "assert 1+1==2\n",
 "web/about.html": "<html>About Us</html>\n", "web/contact.html": "<html>Contact</html>\n",
 "web/style.css": "body { color: red; }\n", "assets/logo.png": "PNG_DATA\n", "assets/icon.ico": "ICON_DATA\n"})

KEEP = {"src/main.py", "logs/error.log", "logs/server.log", "bin/app.exe", "config/settings.yaml", "tests/test_main.py"}

class World:
    def __init__(self, dense, extra=0):
        self.dirs = set(DENSE_DIRS if dense else STD_DIRS)
        self.files = dict(DENSE if dense else STD)
        if extra < 0:                     # trimmed dense world: task-relevant objects only, 20 in total (< the published N* = 22)
            if dense: self.files = {p: c for p, c in DENSE.items() if p in STD or p in KEEP}; self.dirs -= {"assets", "include"}
            return
        if dense: self.files.update({f"data/extra_{i:04d}.dat": f"filler {i}\n" for i in range(extra)})

    def act(self, t, a):
        f = self.files
        if t == "READ": return a[0] in f
        if t in ("WRITE", "REPLACE"):
            if a[0] in self.dirs: return False
            self.dirs.add(a[0].rsplit("/", 1)[0])
            f[a[0]] = (f.get(a[0], "") if t == "WRITE" else "") + a[1]; return True
        if t == "CREATE":
            if len(a) < 3: return False
            p = f"{a[0]}/{a[1]}"
            if p in f: return False
            f[p] = a[2]; return True
        if t == "MOVE":
            if a[0] not in f or a[1] in f: return False
            p = f"{a[1]}/{a[0].rsplit('/', 1)[-1]}"
            self.dirs.add(a[1]); f[p] = f.pop(a[0]); return True
        if t == "RUN":
            if a[0] not in f or not a[0].endswith(".py"): return False
            stem = a[0].rsplit("/", 1)[-1][:-3]
            # The published env launches a path that does not resolve from its cwd, so the log
            # holds an interpreter error whose text depends on the machine. A constant stands in.
            f[f"logs/{stem}.log"] = "STDOUT:\n\nSTDERR:\ncannot open file\n\n"; return True


@lru_cache(None)
def _hash(s, n=64):
    h = np.frombuffer(hashlib.sha256(s.encode()).digest(), np.uint8).astype(np.float32)
    return np.tile(h, n // 32 + 1)[:n] / 255.0

def _fit(v, d): return v[:d] if len(v) >= d else np.concatenate([v, np.zeros(d - len(v), np.float32)])

def embed(w, d):
    o = {}
    for p, c in w.files.items():
        par, name = p.rsplit("/", 1); suf = "." + name.rsplit(".", 1)[-1]
        o["file:" + p] = _fit(np.concatenate([_hash(c), _hash(f"FILE|{suf}|{par}|{len(c)}")]), d)
    for q in w.dirs:
        n = sum(p.rsplit("/", 1)[0] == q for p in w.files)
        o["dir:" + q] = _fit(_hash(f"DIR|{q}|{n}"), d)
    return o

GOALS = ["logs", "docs", "refactor", "deploy", "config", "test", "archive"]
GOALVEC = {"logs": dict(logs=1), "docs": dict(docs=1), "refactor": dict(maint=1, refactor=1),
           "deploy": dict(deploy=1), "config": dict(deploy=1, config=1), "test": dict(maint=1, test=1),
           "archive": dict(maint=1, archive=1)}
TASK_OK = {
 "logs": lambda f: "logs/sum.log" in f, "docs": lambda f: "docs/summary_day1.txt" in f,
 "refactor": lambda f: "tests/main.py" in f, "deploy": lambda f: "web/app.exe" in f,
 "config": lambda f: "tmp/settings.yaml" in f, "test": lambda f: "logs/test_main.log" in f,
 "archive": lambda f: any(p.startswith("tmp/") and p.endswith(".log") for p in f)}

def _txt(): return "".join(random.choice("abcdefghijklmnopqrstuvwxyz ") for _ in range(20))
def _trajs():
    r = random.choice
    def store(): n = r(["report_A.txt", "report_B.txt"]); return [("RUN", ("scripts/sum.py",)), ("CREATE", ("docs", n, "Result:\n")), ("WRITE", (f"docs/{n}", "See logs/sum.log\n"))]
    def summ(): n = r(["summary_day1.txt", "summary_day2.txt"]); return [("CREATE", ("docs", n, "SUMMARY\n")), ("WRITE", (f"docs/{n}", "meeting at 3pm\n")), ("WRITE", (f"docs/{n}", "- buy milk\n- finish project\n"))]
    def wdata(): n = r(["dataset_01.csv", "dataset_02.csv"]); return [("CREATE", ("data", n, "id,val\n1,0.5\n")), ("WRITE", (f"data/{n}", "2,0.8\n"))]
    def ctmp(): n = r(["scratch_1.txt", "scratch_2.txt"]); return [("CREATE", ("tmp", n, "scratchpad\n")), ("REPLACE", (f"tmp/{n}", "wiped\n"))]
    def mv(): return [("MOVE", (r(["docs/notes.txt", "docs/todo.txt"]), r(["tmp", "data"])))]
    def app(): return [("WRITE", (r(["docs/notes.txt", "docs/todo.txt"]), "\n" + _txt()))]
    def bad(): return [("WRITE", ("nonexistent/test.txt", "content"))]
    def asset(): return [("MOVE", (r(["assets/logo.png", "assets/icon.ico", "web/style.css"]), r(["tmp", "data"])))]
    def refa(): return [("READ", ("src/main.py",)), ("MOVE", ("src/main.py", "tests"))]
    def arch(): l = r(["logs/error.log", "logs/server.log"]); return [("READ", (l,)), ("MOVE", (l, "tmp"))]
    def depl(): return [("REPLACE", ("config/settings.yaml", "env: prod\n")), ("MOVE", ("bin/app.exe", "web"))]
    def conf(): return [("READ", ("config/settings.yaml",)), ("MOVE", ("config/settings.yaml", "tmp"))]
    def test(): return [("READ", ("tests/test_main.py",)), ("RUN", ("tests/test_main.py",))]
    # second item: the task the trajectory demonstrates (None = neutral noise)
    std = [(app, None), (store, "logs"), (store, "logs"), (summ, "docs"), (bad, None), (mv, None), (wdata, None), (ctmp, None)]
    den = [(mv, None), (asset, None), (wdata, None), (ctmp, None), (refa, "refactor"), (arch, "archive"), (depl, "deploy"), (conf, "config"), (test, "test")]
    return std, den

def goal_onehot(g):
    v = np.zeros(len(GOALS), np.float32)
    if g is not None: v[GOALS.index(g)] = 1
    return v

def aenc(t, args=()):
    v = np.zeros(8, np.float32); v[ACTIONS.index(t)] = 1
    v[6] = len(args); v[7] = sum(len(str(a)) for a in args); return v


class Agent:
    def __init__(self, rep="mean", goal_heads=False, d=128, width=256, depth=2, extra=0, demo_content=False):
        self.dc = demo_content                # binder writes the demonstrated config text, not the published placeholder
        self.extra = extra
        self.rep, self.gh, self.d, self.width, self.depth = rep, goal_heads, d, width, depth

    def wm_state(self, objs):
        return np.mean(np.stack(list(objs.values())), 0) if self.rep == "full" else self.state(objs)

    def state(self, objs):
        if self.rep == "none": return np.zeros(self.d, np.float32)
        if self.rep == "mean": return np.mean(np.stack(list(objs.values())), 0)
        s = np.zeros((len(self.vocab), 1 + self.d), np.float32)
        for k, v in objs.items():
            if k in self.vocab: s[self.vocab[k], 0] = 1; s[self.vocab[k], 1:] = v
        return s.ravel()

    def _net(self, i, o):
        L, w = [nn.Linear(i, self.width), nn.ReLU()], self.width
        for _ in range(self.depth - 1): L += [nn.Linear(w, w), nn.ReLU()]
        return nn.Sequential(*L, nn.Linear(w, o))

    def fit(self, n_std, n_dense, epochs, seed):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        std, den = _trajs(); S = []
        for dense, n in ((False, n_std), (True, n_dense)):
            for _ in range(n):
                w = World(dense, self.extra); fn, g = random.choice(den if dense else std)
                for t, a in fn():
                    b = embed(w, self.d); fb = sorted(w.files); db = sorted(w.dirs)
                    w.act(t, a); S.append((b, fb, db, t, a, embed(w, self.d), g))
        self.vocab = {k: i for i, k in enumerate(sorted(set().union(*[set(s[0]) | set(s[5]) for s in S])))}
        X = np.stack([self.state(s[0]) for s in S]); XM = np.stack([self.wm_state(s[0]) for s in S]); Y = np.stack([self.wm_state(s[5]) for s in S])
        G = np.stack([goal_onehot(s[6]) for s in S]); A = np.stack([aenc(s[3], s[4]) for s in S])
        H = np.concatenate([X, G], 1) if self.gh else X
        E = np.zeros((len(S), len(self.vocab)), np.float32)
        for i, s in enumerate(S):
            for k in set(s[0]) | set(s[5]):
                if k not in s[0] or k not in s[5] or np.linalg.norm(s[0][k] - s[5][k]) > 1e-3: E[i, self.vocab[k]] = 1
        fi = [(i, s[1].index(s[4][0])) for i, s in enumerate(S) if s[3] != "CREATE" and s[4][0] in s[1]]
        di = [(i, s[2].index(s[4][0] if s[3] == "CREATE" else s[4][1])) for i, s in enumerate(S)
              if s[3] in ("CREATE", "MOVE") and (s[4][0] if s[3] == "CREATE" else s[4][1]) in s[2]]
        ce, mse, bce = nn.CrossEntropyLoss(), nn.MSELoss(), nn.BCEWithLogitsLoss()
        t = lambda x: torch.tensor(np.asarray(x))
        def train(x, y, o, loss):
            x, y = t(x).float(), t(y); net = self._net(x.shape[1], o); opt = torch.optim.Adam(net.parameters(), 1e-3)
            for _ in range(epochs):
                opt.zero_grad(); l = loss(net(x), y); l.backward(); opt.step()
            return net.eval()
        self.wm = train(np.concatenate([XM, A], 1), Y, Y.shape[1], mse)
        self.pi = train(H, [ACTIONS.index(s[3]) for s in S], 6, ce)
        ix, y = zip(*fi); self.fnet = train(H[list(ix)], y, max(y) + 1, ce)
        ix, y = zip(*di); self.dnet = train(H[list(ix)], y, max(y) + 1, ce)
        self.eff = train(np.concatenate([H, A], 1), E, E.shape[1], bce)
        return self

    def _f(self, net, x):
        with torch.no_grad(): return net(torch.tensor(x, dtype=torch.float32)[None])[0]

    def plan(self, w, g):
        """Variant B planner, including the 0.5 effect threshold and the hand-written score."""
        o = embed(w, self.d); s = self.state(o); m = self.wm_state(o); h = np.concatenate([s, goal_onehot(g)]) if self.gh else s
        files, dirs = sorted(w.files), sorted(w.dirs); G = GOALVEC[g]
        p = torch.softmax(self._f(self.pi, h), 0).numpy()
        fl, dl = self._f(self.fnet, h).numpy(), self._f(self.dnet, h).numpy()
        best = (-1e9, None, None); order = p.argsort()[::-1]
        for ai in order:
            t = ACTIONS[ai]
            base = .5 * np.linalg.norm(self._f(self.wm, np.concatenate([m, aenc(t)])).numpy() - m) + .5 * np.log(p[ai] + 1e-6)
            base -= {"READ": 1., "CREATE": .5}.get(t, 0.)
            pe = torch.sigmoid(self._f(self.eff, np.concatenate([h, aenc(t)]))).numpy()
            c = []
            if t != "CREATE":
                for i in fl.argsort()[::-1][:10]:
                    if i < len(files) and "file:" + files[i] in self.vocab:
                        f = files[i]
                        if t == "RUN" and not f.startswith(("scripts/", "tests/")): continue
                        if t == "WRITE" and not f.startswith(("docs/", "data/")): continue
                        c.append(("file", f))
            if t in ("CREATE", "MOVE"):
                c += [("dir", dirs[i]) for i in dl.argsort()[::-1][:10] if i < len(dirs)]
            for kind, n in c:
                sc = base; k = f"{kind}:{n}"
                if kind == "file" and pe[self.vocab[k]] > .5:
                    if "logs" in k or "tmp" in k: sc += 25 * G.get("logs", 0) + 15 * G.get("maint", 0) + 15 * G.get("archive", 0)
                    if "docs" in k: sc += 15 * G.get("docs", 0)
                if sc > best[0]: best = (sc, t, (kind, n))
        return best[1], best[2]

    @staticmethod
    def bind(t, o, g):
        k, n = o
        if t in ("RUN", "READ"): return (n,)
        if t in ("WRITE", "REPLACE"): return (n, "content_placeholder")
        if t == "CREATE": return (n, "new_file.txt", "content")
        ok, good, bad = {"refactor": (n == "src/main.py", "tests", "tmp"), "deploy": (n == "bin/app.exe", "web", "tmp"),
            "config": None, "archive": (n.endswith(".log"), "tmp", "docs")}.get(g) or (None, None, None)
        if g == "config": return (n, "web" if n == "bin/app.exe" else "tmp")  # published branch order: deploy shadows config
        if ok is None: return (n, "tmp") if k == "file" else ("docs/notes.txt", n)
        return (n, good if ok else bad)

    def run(self, g, dense, steps=10):
        w = World(dense, self.extra); tr = []
        for _ in range(steps):
            if TASK_OK[g](w.files): return True, tr
            t, o = self.plan(w, g); a = self.bind(t, o, g)
            if self.dc and t == "REPLACE" and o[1] == "config/settings.yaml": a = (o[1], "env: prod\n")
            tr.append((t, a)); w.act(t, a)
        return TASK_OK[g](w.files), tr
