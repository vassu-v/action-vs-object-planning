#!/bin/sh
# regenerate tables and RESULTS.md (run from experiments/fs)
set -e
OMP_NUM_THREADS=1 python round3/analyze.py > /dev/null
python round3/curate.py b20k > round3/_t20.md
python round3/curate.py b100k | grep -v "| – | – | – | – |" > round3/_t100.md
grep -E "^\| ptr \|" round3/tables.md | grep -v "128-512" > round3/_tptr.md
grep -E "^\| (ref|old|r2) \|" round3/tables.md | grep -v -- "-512 |" > round3/_told.md
grep -E "^\| A \| slot head h(256|512) b20k" round3/tables.md | grep -v -- "-512 |" > round3/_tmask.md
python - <<'PY'
from pathlib import Path
p = Path("round3"); t = (p / "RESULTS.template.md").read_text()
for k in ["t20", "t100", "tptr", "told", "tmask"]:
    t = t.replace("{{%s}}" % k, (p / f"_{k}.md").read_text().strip())
t = t.replace("{{coh}}", (p / "coherence.txt").read_text().strip())
(p / "RESULTS.md").write_text(t)
PY
rm round3/_t*.md
