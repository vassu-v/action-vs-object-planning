# Pooling is a code with a capacity

An independent rework of the "pooling ceiling" paper. The paper is [`paper/main.pdf`](paper/main.pdf).

| Path | Contents |
|---|---|
| `src/theory.py` | the formulas in the paper (information ceiling, exact matched-filter accuracy, solver for the published equation) |
| `src/audit.py`, `src/exp_repair.py` | audit and rerun of the released `paperv2` code; interface-repair experiment |
| `src/exp_codes.py`, `exp_vn.py`, `exp_lmmse.py`, `exp_sic.py` | random-code simulations |
| `src/exp_trained.py`, `exp_frozen.py`, `exp_agent.py` | trained agents, frozen-encoder control, closed-loop agent |
| `src/exp_controls.py` | iterative readout in slots, without `N`, and told which objects are present; learning-rate check |
| `src/exp_words.py` | word-vector embeddings (needs spaCy `en_core_web_md`) |
| `src/figures.py` | builds every figure, table and number in the paper from `data/` |
| `reviews/` | what each review round raised and what was done about it |

Requirements: Python 3, numpy, scipy, pandas, matplotlib, torch (CPU is enough).

    python src/exp_trained.py data/trained.csv            # resumable; P=4 workers
    python src/exp_trained.py data/trained_sa.csv --sa    # Slot Attention
    python src/exp_frozen.py
    python src/exp_controls.py data/controls.csv          # resumable
    python src/exp_agent.py data/agent.csv
    python src/exp_repair.py                              # interface repairs
    python src/exp_repair.py --ablate                     # state deleted
    python src/exp_repair.py --counts                     # state replaced by counts
    python src/figures.py && cd paper && latexmk -pdf main.tex
