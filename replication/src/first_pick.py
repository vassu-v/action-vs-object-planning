"""Strict grounding metric for the dense world: does the agent's FIRST (action, object) pick name the task's object?
Avoids counting agents that shuffle files until the task condition happens to hold."""
import json, sys, collections
OK = {"refactor": lambda o: o == "src/main.py", "archive": lambda o: o in ("logs/error.log", "logs/server.log", "logs/access.log"), "config": lambda o: o == "config/settings.yaml",
      "deploy": lambda o: o in ("config/settings.yaml", "bin/app.exe"), "test": lambda o: o == "tests/test_main.py"}
g = collections.defaultdict(list)
for l in open(sys.argv[1]):
    x = json.loads(l)
    if x["exp"] in ("ablate", "N"): g[x["rep"], {-1: 20, 0: 41, 400: 441}[x.get("extra", 0)], x["goal"]].append(x)
print("| heads see | N | goal | seeds | " + " | ".join(OK) + " | total /50 |\n|" + "---|" * 10)
for k, v in sorted(g.items()):
    c = [sum(bool(x["dense_first"][t]) and f(x["dense_first"][t][1][0]) for x in v) for t, f in OK.items()]
    print(f"| {k[0]} | {k[1]} | {'yes' if k[2] else 'no'} | {len(v)} | " + " | ".join(map(str, c)) + f" | {sum(c)} |")
