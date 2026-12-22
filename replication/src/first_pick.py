"""Strict grounding metric for the dense world: does the agent's FIRST (action, object) pick name the task's object, with an action that the
demonstrations use on it? The object-only count is printed too: it is looser (it credits MOVE tests/test_main.py for the test task, which needs RUN).
Avoids counting agents that shuffle files until the task condition happens to hold."""
import json, sys, collections
OK = {"refactor": lambda o: o == "src/main.py", "archive": lambda o: o in ("logs/error.log", "logs/server.log", "logs/access.log"), "config": lambda o: o == "config/settings.yaml",
      "deploy": lambda o: o in ("config/settings.yaml", "bin/app.exe"), "test": lambda o: o == "tests/test_main.py"}
ACT = {"refactor": lambda a, o: a in ("READ", "MOVE"), "archive": lambda a, o: a in ("READ", "MOVE"), "config": lambda a, o: a in ("READ", "MOVE"),
       "deploy": lambda a, o: (a, o) in (("REPLACE", "config/settings.yaml"), ("MOVE", "bin/app.exe")), "test": lambda a, o: a in ("READ", "RUN")}
g = collections.defaultdict(list)
for l in open(sys.argv[1]):
    x = json.loads(l)
    if x["exp"] in ("ablate", "N"): g[x["rep"], {-1: 20, 0: 41, 400: 441}[x.get("extra", 0)], x["goal"]].append(x)
print("| heads see | N | goal | seeds | " + " | ".join(OK) + " | total /50 | object only /50 |\n|" + "---|" * 11)
for k, v in sorted(g.items()):
    hit = lambda t, act: sum(bool(p := x["dense_first"][t]) and OK[t](p[1][0]) and (not act or ACT[t](p[0], p[1][0])) for x in v)
    c = [hit(t, True) for t in OK]
    print(f"| {k[0]} | {k[1]} | {'yes' if k[2] else 'no'} | {len(v)} | " + " | ".join(map(str, c)) + f" | {sum(c)} | {sum(hit(t, False) for t in OK)} |")
