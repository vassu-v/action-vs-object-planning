"""Analysis of an R1 dump (default logs/r1_step1_wd_bm1.jsonl, which reproduces logs/baseline_mixed300.jsonl
exactly). Usage: python r1_analyze.py [dump] [reference baseline log]. Writes results/r1_<dump>_summary.json."""
import json, collections, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
DUMP = sys.argv[1] if len(sys.argv) > 1 else "logs/r1_step1_wd_bm1.jsonl"
REF = sys.argv[2] if len(sys.argv) > 2 else "logs/baseline_mixed300.jsonl"
rows = [json.loads(l) for l in open(HERE / DUMP)]
tasks = [r for r in rows if r["kind"] == "task"]
states = {(r["seed"], r["env"]): r for r in rows if r["kind"] == "state"}
ref = [json.loads(l) for l in open(HERE / REF)]
tk = {(r["train_seed"], r["env"], r["task"]): r for r in ref
      if (r.get("kind") == "plan" and r.get("top_k") == "10") or r.get("variant") == "B"}
rep = {}
# 1. consistency with baseline_topk.py (same 1-thread recipe)
match = [r["trace"] == tk[(r["seed"], r["env"], r["task"])]["trace"] for r in tasks if (r["seed"], r["env"], r["task"]) in tk]
rep["trace_match_with_" + Path(REF).stem] = f"{sum(match)}/{len(match)}"
succ = collections.Counter((r["env"], r["task"]) for r in tasks if r["success"])
rep["successes_out_of_10"] = {f"{e}/{t}": succ.get((e, t), 0) for e in ["standard", "dense"]
                              for t in ["log", "summary", "archive", "refactor", "deploy", "config", "test"]}
# 2. identical first action across tasks within a seed
ident = {}
for env in ["standard", "dense"]:
    tl = ["log", "summary", "archive"] if env == "standard" else ["log", "summary", "archive", "refactor", "deploy", "config", "test"]
    n_all_same, firsts = 0, []
    for s in range(10):
        ch = [tuple(map(str, next(r for r in tasks if r["seed"] == s and r["env"] == env and r["task"] == t)["chosen"][:2])) for t in tl]
        n_all_same += len(set(ch)) == 1
        firsts.append(ch[0] if len(set(ch)) == 1 else ch)
    ident[env] = dict(seeds_all_tasks_same_first_choice=f"{n_all_same}/10", per_seed=[str(f) for f in firsts])
rep["identical_first_choice"] = ident
# 3. goal sensitivity and ties at step 1
gs = collections.defaultdict(lambda: collections.Counter())
for r in tasks:
    c = r["cands"]; best = max(x["score"] for x in c)
    nties = sum(1 for x in c if abs(x["score"] - best) < 1e-9)
    gpart = [x for x in c if x["goal_part"] != 0]
    best_has_goal = any(abs(x["score"] - best) < 1e-9 and x["goal_part"] != 0 for x in c)
    key = (r["env"], r["task"])
    gs[key]["n"] += 1
    gs[key]["any_goal_term"] += bool(gpart)
    gs[key]["chosen_has_goal_term"] += best_has_goal
    gs[key]["tie_at_best"] += nties > 1
    gs[key]["ties_total"] += nties
    gs[key]["ncands"] += len(c)
rep["step1"] = {f"{k[0]}/{k[1]}": dict(v) for k, v in sorted(gs.items())}
# 4. tie structure: how many candidates share the chosen score in general (across all tasks)
allties = [sum(1 for x in r["cands"] if abs(x["score"] - max(y["score"] for y in r["cands"])) < 1e-9) for r in tasks]
rep["ties_overall"] = dict(episodes=len(allties), with_tie=sum(t > 1 for t in allties),
                           median_tied=sorted(allties)[len(allties) // 2], max_tied=max(allties))
# 5. dense MOVE effect probabilities on log files and on the MOVE slate
lp = []
for s in range(10):
    st = states[(s, "dense")]
    ep = st["effect_probs"]["MOVE"]
    logs = {k: v for k, v in ep.items() if k.endswith(".log")}
    top = sorted(ep.items(), key=lambda kv: -kv[1])[:4]
    slate_logs = [o[1] for o in st["slates"]["MOVE"] if o[1].endswith(".log")]
    lp.append(dict(seed=s, max_log_prob=max(logs.values()) if logs else None, top=top, logs_in_move_slate=slate_logs,
                   run_slate=[o[1] for o in st["slates"]["RUN"]]))
rep["dense_move_effects"] = lp
json.dump(rep, open(HERE / ("results/r1_" + Path(DUMP).stem + "_summary.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != "dense_move_effects"}, indent=1))
for x in lp:
    print(x["seed"], "maxlogP", x["max_log_prob"], "logs in MOVE slate", x["logs_in_move_slate"], "top", x["top"][:3], "RUN slate", x["run_slate"])
