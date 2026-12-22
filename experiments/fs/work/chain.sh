#!/bin/bash
export OMP_NUM_THREADS=1
while [ $(pgrep -f "fsexp/run.py --threads 1 --seeds" | wc -l) -ge 2 ]; do sleep 10; done
python /home/claude/action-vs-object-planning/experiments/fs/baseline_topk.py --out /home/claude/action-vs-object-planning/experiments/fs/logs/baseline_topk.jsonl --workdir /home/claude/action-vs-object-planning/experiments/fs/work/btk > /home/claude/action-vs-object-planning/experiments/fs/logs/baseline_topk.out 2>&1 &
while [ $(pgrep -f "fsexp/run.py --threads 1 --seeds" | wc -l) -ge 1 ]; do sleep 10; done
python /home/claude/action-vs-object-planning/experiments/fs/fsexp/run.py --threads 1 --emb orig --d 64 128 256 --seeds 0 1 2 3 4 --out /home/claude/action-vs-object-planning/experiments/fs/logs/fs_orig_mean.jsonl > /home/claude/action-vs-object-planning/experiments/fs/logs/fs_orig_mean.out 2>&1
python /home/claude/action-vs-object-planning/experiments/fs/fsexp/run.py --threads 1 --pooling max --d 64 256 --seeds 0 1 2 3 4 --out /home/claude/action-vs-object-planning/experiments/fs/logs/fs_gauss_max.jsonl > /home/claude/action-vs-object-planning/experiments/fs/logs/fs_gauss_max.out 2>&1
wait
