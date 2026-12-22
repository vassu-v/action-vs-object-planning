import json, math
from pathlib import Path
S = json.load(open(Path(__file__).parent / "summary.json"))
R = {(r["method"], r["d"]): r for r in S["rows"]}
SL = {s["method"]: s for s in S["slopes"]}
PICK = [
 ("OMP (dict + N)", "OMP (dict + N) [r1 logs]"),
 ("OMP (dict, no N)", "OMP (dict, no N) [r2 logs]"),
 ("set dec. h512 b20k + fixed rank, N given", "set dec. h512 + fixed rank, N given"),
 ("set dec. h256 b20k + fixed rank, N given", "A: set dec. h256 + fixed rank, N given"),
 ("set dec. h512 b20k + fixed rank, N inferred", "set dec. h512 + fixed rank, N inferred"),
 ("set dec. h256 b20k + fixed rank, N inferred", "A: set dec. h256 + fixed rank, N inferred"),
 ("slot head h256 b20k, mask mN", "slot head h256, mask 1..N"),
 ("slot head h512 b20k, mask mN", "A: slot head h512, mask 1..N"),
 ("slot head h256 + aux set loss b20k, mask mN", "C: slot h256 + aux 640-label set loss"),
 ("slot head h512 + aux set loss b20k, mask mN", "C: slot h512 + aux 640-label set loss"),
 ("set dec. h512 + learned rank, two-stage b20k, mask mN", "B: set dec. + learned rank, two-stage"),
 ("set dec. + learned rank, end-to-end (CE+BCE) b20k, mask mN", "B: set dec. + learned rank, end-to-end"),
 ("learned rank trained on true set, input = decoded set b20k, mask mN", "B: learned rank (trained on true sets) on decoded set"),
 ("learned rank trained on true set, input = true set b20k, mask mN", "B (oracle): learned rank on the TRUE set, no z"),
]
import sys
tag = sys.argv[1] if len(sys.argv) > 1 else "b20k"
print("| method | d=128 | d=256 | d=512 | slope/doubling 128-512 |\n|---|---|---|---|---|")
for k, lab in PICK:
    k = k.replace("b20k", tag)
    cells = []
    for d in (128, 256, 512):
        r = R.get((k, d))
        if r is None:
            cells.append("–"); continue
        ci = "" if r["lo"] is None or (isinstance(r["lo"], float) and math.isnan(r["lo"])) else f" [{r['lo']:.3f}, {r['hi']:.3f}]"
        cells.append(f"{r['pk']:.3f}{ci} (n={r['n']})")
    s = SL.get(k)
    sl = "–" if s is None else (f"{s['s']:+.3f}" + ("" if math.isnan(s["lo"]) else f" [{s['lo']:+.3f}, {s['hi']:+.3f}]") + f" (n={s['n']})")
    print(f"| {lab} | " + " | ".join(cells) + f" | {sl} |")
