# Timed training on Connect 5

An agent gets a fixed wall-clock budget in a Prime Intellect CPU sandbox to train a Connect 5 player with
[connect-k](https://github.com/liujonathan24/connect-k)'s PPO trainer. A fixed panel of judge bots then plays the
player it hands in. The clock runs while the agent thinks and while its tools run, so the task measures whether an
agent plans its time when one tool call (a training run) takes most of the budget.

The game, its 13 bots and the trainer are the connect-k contest code at a pinned commit (`scripts/get_connectk.sh`,
`.cache/connect-k`). The game and bots run in C on all cores and the networks are small MLPs, so a CPU trains them fast.

## Design (first version: a task ladder)

Three levels add training parts one at a time: (1) PPO against the bots, (2) plus self-play, (3) plus MCTS. The
budget is 10 minutes, and the agent hands in its player with a `submit` command. The proposal is the
[Timing-Critical Agents doc](https://claude.ai/artifact/XbrTgxC2PYfnjEDctxKaQb).

## Pilot 1: the Prime CPU (`data/connectk/pilot_cores`)

notebook_a's default trainer against all 13 handout bots, 10 minutes, 5 seeds per core count, all 15 sandboxes at
once (`scripts/connectk_bench.sh data/connectk/pilot_cores "2 4 8" "0 1 2 3 4" 10 all`). Every sandbox had an AMD
EPYC 9255. The score is the greedy mean against the 13 handout bots (25 openings, both colors).

| Cores | Samples/s | Spread of speed | PPO updates | Mean score | Worst to best |
|---|---|---|---|---|---|
| 2 | 6,735 ± 166 | 2.5% | 494 | 0.53 ± 0.05 | 0.47 to 0.59 |
| 4 | 10,312 ± 113 | 1.1% | 757 | 0.65 ± 0.04 | 0.59 to 0.70 |
| 8 | 11,308 ± 117 | 1.0% | 829 | 0.65 ± 0.07 | 0.59 to 0.76 |

- The CPU is stable: speed varies by 1% to 2.5% between runs at one core count. Seed noise dominates the score.
- 8 cores train 10% faster than 4 and score no better: the trainer uses about 4 cores. **We use 4 cores.**
- `os.cpu_count()` in a Prime VM sandbox is the sandbox's own core count, so the trainer's default threads are right.

## Judge panel (`subagents_bench/connectk/panel.py`)

A round robin of the 13 handout bots and connect-k's 4 held-out Connect 6 bots cut to lines of 5
(`python -m subagents_bench.connectk.calibrate --openings 16`, 32 games per pair, `random` at 0;
`data/connectk/calibration_connect5.txt`). The held-out bots beat every handout bot on Connect 5 too (0.53 to 1.00
against `planner`, `search4`, `threats` and `mcts`). Ten bots, sorted by Elo, are dealt in turn: the agent trains
against the 5 given bots and is judged on the 5 held-out bots. The given bots must be handout bots, because the
trainer plays its opponents inside the C engine, so only one strong bot fits, at the top (`h_hunter`: the Elo of
`h_deep`, about 3 times faster).

| Rank | Bot | Elo | Set | Baseline score |
|---|---|---|---|---|
| 1 | `sloppy` | 569 | given | 0.67 |
| 2 | `mirror` | 735 | held out | 0.18 |
| 3 | `rusher` | 842 | given | 0.80 |
| 4 | `edge` | 1049 | held out | 0.22 |
| 5 | `stacker` | 1126 | given | 0.64 |
| 6 | `mcts` | 1208 | held out | 0.06 |
| 7 | `turtle` | 1337 | given | 0.63 |
| 8 | `planner` | 1364 | held out | 0.17 |
| 9 | `threats` | 1420 | given | 0.35 |
| 10 | `h_hunter` | 1526 | held out | 0.10 |

**Panel baseline** (`data/connectk/panel_baseline`): the default trainer against the 5 given bots, 10 minutes on
4 cores, 5 seeds. It scores 0.62 ± 0.13 on the given bots and 0.15 ± 0.13 on the held-out bots; the gap is 0.40 to
0.54 in every seed. Training against 5 bots overfits to them: `mirror` (Elo 735) holds the net to 0.18, while the net
trained against all 13 bots scored 0.64 against it. Grading one network takes about 25 s on 4 cores (250 games).
