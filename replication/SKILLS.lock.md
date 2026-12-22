# Agent skills used in this workspace

Copied into the untracked `.claude/skills/` folder after a scan for network calls, shell-outs and injected instructions.
The third-party files are not committed. No installer or hook was run.

| Source (GitHub) | Commit | Skills |
|---|---|---|
| KalarisLabs/research-agent-skills | 7c056d85307425bfbb5b090044bb5932f56b7124 | autoresearch, peer-review, scientific-critical-thinking, experimental-design, statistical-analysis, hypothesis-generation, reproducibility-statement |
| anthropics/claude-plugins-official | c9308d8f85c0dd11919e9c9620743e5246980241 | math-olympiad, math-proof (siege, solo) |

To rebuild: clone each repository at that commit and copy the named folders to `.claude/skills/`.
