import json, sys, collections
K = ("exp", "rep", "goal", "d", "n_std", "width", "extra", "demo_content"); g = collections.defaultdict(list)
for p in sys.argv[1:]:
    for l in open(p): x = json.loads(l); g[tuple(x.get(k, "") for k in K)].append(x)
print("| " + " | ".join(K) + " | seeds | env | " + " | ".join(["logs", "docs", "refactor", "deploy", "config", "test", "archive"]) + " | distinct first picks over 7 goals (mean) |")
print("|" + "---|" * 18)
for k, v in sorted(g.items(), key=str):
    for e in ("std", "dense"):
        # first pick = (action, primary object); destination is dropped because the binder sets it from the goal
        n = [len({(a[0], a[1][0]) for a in x[e + "_first"].values() if a}) for x in v]
        print("|", " | ".join(map(str, k)), "|", len(v), "|", e, "|", " | ".join(str(sum(x[e][t] for x in v)) for t in v[0][e]), "|", f"{sum(n)/len(n):.1f} |")
