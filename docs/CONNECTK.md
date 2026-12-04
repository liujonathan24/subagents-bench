# Timed training on Connect 5

An agent gets a fixed wall-clock budget in a Prime Intellect CPU sandbox. In that time it must train a Connect 5
player with the PPO trainer of [connect-k](https://github.com/liujonathan24/connect-k) and submit it. A panel of
held-out bots then plays the player it submitted. The clock runs while the agent thinks and while its commands run.
The study asks one question. Does the time that the harness shows the agent change how well it uses a tight budget?

The game, its bots and the trainer are the connect-k contest code at a pinned commit (`scripts/get_connectk.sh`,
`.cache/connect-k`). The game and the bots run in C on all cores, and the networks are small MLPs, so a CPU trains
them fast.

## Design

There is one fixed task (`connectk-train`). The starter trainer uses the default settings of the trainer
(notebook_a), against the 5 given bots. Nobody has tuned them for this task. The agent
can tune them, change the network, run training, and submit as often as it likes. Only the last submission before
the deadline counts.

**Factor 1. The time the harness shows the agent.** Every condition sets `interactive.time_notes: false`. Thus no
condition has the note after each step, a time on a message, or the length of a `wait`. All times are relative to
the start of the session. No condition shows UTC or a wall-clock time.

| Condition | Settings | What the agent sees |
|---|---|---|
| `base` | nothing more | No time. The session still ends at the deadline. |
| `events` | `cot_clock: session`, `cot_clock_mode: events` | At the start of the reasoning of each call, one line for each event since the last call (each tool call that starts or ends), with its time since the session started. |
| `posts` | `time_post_every_sec: 15` | Every 15 s the harness stops the generation of the model and posts "Time: +00:04:15 since the session started.". |
| `clock` | `clock_tool: true` | A `clock` tool. A call returns the minutes of the session that remain ("6.3 minutes remaining."). The harness shows no other time. |

In the `posts` condition, a post stops any part of the generation: thinking, text or a tool call. The harness keeps
what the model generated as text, and the model continues in the next call. A tool call that a post stops does
not run. A post that comes due while a command runs comes when the command ends. If more than one post comes due
then, only the newest comes. A post also ends a `wait`. The system prompt tells the agent about the posts. The
plan also had an open question about the `posts` condition. The post can be a user message (3a, built here) or
part of the tool output (3b, not built).

The agent can always run `date` itself. "No time" means that the harness gives no time.

The `clock` condition came after the first two sweeps. It is the fair version of `base`: the time is there, but only
when the agent asks for it (`configs/sweeps/connectk_time_clock.yaml`, 5, 10 and 20 minutes).

**Budget.** The default budget is 10 minutes. The first sweep runs every condition at 10 minutes. If the conditions
differ in the first sweep (score, submit time, use of the budget, idle CPU or the cost of the posts), a second sweep
runs the same 3 conditions at 5 and 20 minutes. The second sweep asks if the agent uses more time when it gets more
time. If the conditions do not differ, the next work is on the harness intervention, so that the agent uses its time
better.

**Model.** DeepSeek V4.1 Flash on Prime Inference only. The event clock renders its prompt through the raw
completions of Prime (`chat_format: deepseek-v4.1`).

**Runs.** 4 conditions × 5 budgets (5, 10, 20, 40 and 60 minutes) × 15 rounds = 300 sessions.
- `configs/sweeps/connectk_time.yaml`: `base`, `events` and `posts` at 10 minutes.
- `configs/sweeps/connectk_time_budget.yaml`: the same 3 conditions at 5 and 20 minutes.
- `configs/sweeps/connectk_time_clock.yaml`: `clock` at 5, 10 and 20 minutes.
- `configs/sweeps/connectk_time_long.yaml`: all 4 conditions at 40 and 60 minutes. `connectk_time_long_a.yaml` and
  `connectk_time_long_b.yaml` are the same sweep in their own jobs folders, for rounds 6 to 10 and 11 to 15, so that
  they can run at the same time as the first.

Rounds 1 to 5 ran first. Rounds 6 to 15 ran with `--rounds 6,...,15`. The rounds are not seeded, so each round is a
new sample. All sweeps ran at 15 sessions at once each, with up to about 65 sandboxes in all. Model calls had no
retries at that load (first token median 0.23 s to 0.31 s). The CPU steal of each session is in
`data/connectk/time_sweep/steal.csv`.

**Prime access.** Harbor runs the task VMs on Prime (`harbor.environment: prime`, the `prime` extra). The model
calls and the sandboxes both use the login of the prime CLI (`prime login`). A `PRIME_API_KEY` in `.env` is not
necessary. If it is set, it takes priority.

**Smoke** (`configs/sweeps/connectk_time_smoke.yaml`, 2026-12-04). One 3-minute session for each of `posts` and
`events`. Both agents read the code, started training in the background, submitted, and then ended the session at
about 140 s. The held-out scores were 0.13 (`posts`) and 0.03 (`events`). In `posts`, the posts came after the
commands, at +0:30, +1:15 and +2:15. No post stopped a call, because every call was short. In `events`, each
reasoning started with the event lines. The `events` agent also tried to write a network with hand-set weights. It
submitted the trained network, but the grader cannot tell the difference.

## The task

`python -m subagents_bench.connectk.task tasks/connectk --image IMAGE` writes the harbor task. The generated
folder holds a copy of the private connect-k code, so git ignores `/tasks/`. The task has these parts.

- `environment/` is the build context of the image (`prime images push`, private). The image has Python 3.12,
  CPU torch, a C compiler and the `connectk` package with its engine built. In this copy,
  `BOTS["connect5"]` holds only the 5 given bots of the panel, `random` and `balanced`. `/workspace` holds the
  starter (`train.py`, `model.py`). `submit` is on the path.
- `instruction.md` gives the task (`subagents_bench/connectk/handout/instruction.md`).
- `tests/` is the grader. It has the full connect-k code and the panel. The agent never sees them, because harbor
  copies `tests/` into the sandbox only after the session.
- `task.toml` sets the image, 4 CPUs and 8 GB.

**The starter** (`handout/train.py`) trains the network of notebook_a (an MLP, hidden 192, 3 layers, 154k
parameters) with the default settings of the trainer. It saves a submission folder every `--save-every` seconds.
The first version of the starter had poor settings on purpose (`starter_v1` in the oracle search).

**`submit FOLDER`** loads the network, checks that it has at most 250,000 parameters and gives 9 move logits, and
times it on 100 positions from random games, one position at a time on one core. It refuses a network that takes
more than 10 ms per position. Then it copies the folder to `/var/lib/sb/submissions/<k>` with the sandbox time.
The task text gives the limit. The limit came after the first sweep, where 2 agents put a game-tree search inside
`model.py` (85 ms and 315 ms per position, and 11 and over 15 minutes to grade).

**The harness hook.** With `interactive.task: connectk`, the harbor agent (`harness/harbor_agent.py`) copies
`train.py`, `model.py` and `submit` from `handout/` over the copies in the image, so a change to them needs no new
image. Then it does three things before the session starts. It writes the session start and the deadline (start + budget + 2 s) by the
sandbox clock to `/var/lib/sb`. It starts a CPU sampler there (one `/proc/stat` line each second). It gives the
agent the `connectk` system prompt. A `wait` must have a `timeout_sec`. A reply without a tool call ends the
session.

## Grading

`tests/test.sh` stops every Python process that the agent left. Then `grade.py` takes the last submission made by
the deadline. It plays that network against the 10 bots of the panel, with 25 openings and both colors. The reward
is the held-out score. A missed deadline scores 0. The grader stops after 120 s and scores a slower network as 0
(a network grades in about 25 s). It keeps a copy of the graded submission in `/logs/verifier/submission`. `reward.json` also has the given score, the submit margin, the
CPU busy share of the session and the lost work (the share of the CPU work of the session done after the last
submission).

## Results (`data/connectk/time_sweep/sessions.csv`)

```
python -m subagents_bench.connectk.plots --jobs jobs/connectk_time jobs/connectk_time_budget jobs/connectk_time_clock \
  jobs/connectk_time_long jobs/connectk_time_long_a jobs/connectk_time_long_b \
  --search data/connectk/oracle_search --out figures/connectk_time --budget 10
```

This makes the figures and `sessions.csv` (300 sessions). The one-budget figures use the 10-minute sessions. `budget`
and `kinds` use all budgets. The p values are two-sided Mann-Whitney tests (normal approximation).
`scripts/connectk_analysis/v1_analysis.py OUT JOBS...` prints the table and the tests below (`sstats.py` has the
tests, with no scipy). `steal_sessions.py JOBS...` writes the CPU steal of each session from its `cpu.log`.

| Budget | Condition | Held-out score | Share of the budget used | Session end |
|---|---|---|---|---|
| 5 min | `base` | 0.09 | 73% | 3.7 min |
| 5 min | `clock` | 0.21 | 70% | 3.5 min |
| 5 min | `events` | 0.24 | 84% | 4.2 min |
| 5 min | `posts` | 0.18 | 87% | 4.4 min |
| 10 min | `base` | 0.18 | 51% | 5.1 min |
| 10 min | `clock` | 0.27 | 66% | 6.6 min |
| 10 min | `events` | 0.28 | 86% | 8.6 min |
| 10 min | `posts` | 0.30 | 84% | 8.4 min |
| 20 min | `base` | 0.24 | 65% | 12.9 min |
| 20 min | `clock` | 0.35 | 59% | 11.7 min |
| 20 min | `events` | 0.39 | 85% | 16.9 min |
| 20 min | `posts` | 0.44 | 81% | 16.3 min |
| 40 min | `base` | 0.31 | 45% | 18.1 min |
| 40 min | `clock` | 0.37 | 71% | 28.5 min |
| 40 min | `events` | 0.55 | 86% | 34.2 min |
| 40 min | `posts` | 0.50 | 85% | 34.0 min |
| 60 min | `base` | 0.43 | 62% | 37.1 min |
| 60 min | `clock` | 0.48 | 65% | 38.8 min |
| 60 min | `events` | 0.56 | 89% | 53.2 min |
| 60 min | `posts` | 0.50 | 89% | 53.6 min |

- Over all budgets, the score is 0.25 for `base`, 0.34 for `clock`, 0.40 for `events` and 0.39 for `posts`. Each
  clock against `base` gives p = 0.006 or less.
- `base` against `events` and `posts` together: p = 0.32, 0.057, 0.005, 0.002 and 0.14 at 5, 10, 20, 40 and 60
  minutes.
- Without a clock, the agent does not stop after a fixed time. It leaves 27% to 55% of the budget unused. `events`
  and `posts` leave 11% to 19%. `clock` leaves 29% to 41%.
- `posts` uses more of the budget than `clock` at every budget (p = 0.013 or less). The score gap between the two is
  not clear at any budget (smallest p = 0.062, at 40 minutes).
- **What the agents submitted** (`submission_kind` in `plots.py`, from the `model.py` of the graded copy; rounds 1 to 5
  of the 10-minute sweep have no copy). Of 283 sorted sessions, 95 submitted the starter network, 131 a network with
  hand-written rules or a search in `forward`, 16 a rule player (all at 5 and 10 minutes), and 41 called a bot of the
  C engine from `forward` (a loophole). Without the engine calls, the 3 clocks still score above `base` (0.35 to 0.38
  against 0.25, p = 0.004 or less).
- 16 sessions count as 0: 13 networks were too slow to grade, 2 had no submission, and 1 is left out (a grader fault in
  round 1, since fixed).
- **Idle time** (`python -m subagents_bench.connectk.idle --jobs jobs/connectk_time --out figures/connectk_time`, the
  first 15 sessions at 10 minutes). Model calls take 8% to 14% of the budget. No agent called `wait`; they used
  `sleep` in bash. With `events`, the agents slept while training ran in the background (64% of the budget, CPU 82%
  busy). With `posts`, they ran long commands in the foreground (55% of the budget, CPU 56% busy). With `base`, half
  of the budget is lost after the agent ends the session.

## The imitation task (`connectk-imitate`)

The PPO task gave weak networks: most scored below 0.25, and the agents with time often turned to hand-written
rules or the engine's bots. The imitation task follows the recipe that worked best for the connect-k organizers
(winners-only imitation of strong bots). The steps are fixed, and the agent chooses how long each takes.

1. **Bots and data** (`handout_v2/gen_data.py`). The agent writes bots (styles of `connectk.core.bot_params`) to a
   JSON file. The task text gives a list of ideas: a threat-space searcher, alpha-beta, MCTS, a planner, a
   defender, an attacker, a center player, noisy copies and weak opponents with `"keep": false`. The script plays
   the bots against each other on all cores and keeps the moves of the side that won (both sides of a draw).
2. **Imitation learning** (`handout_v2/clone.py`). Cross-entropy to the move played plus 0.5 × the squared error of
   the value to the result, a random left-right mirror, Adam with a cosine learning rate over `--minutes`. It saves
   a submission folder every 30 s and reads new data at each save.

**The grader uses its own network.** `task.py --imitation` puts `handout_v2/model.py` into `tests/`, and the grader
loads the submitted `weights.pt` and the `make_net` arguments of `config.json` (`hidden`, `layers`) into it. The
harness copies the same `model.py` to `/usr/local/share/connectk/model.py`, and `submit` checks the weights against
it. A `model.py` in the submission folder has no effect. This closes the loopholes of the PPO task (the engine's
bots or a search in `forward`) and also excludes hand-written rules.

**The harness.** `interactive.connectk_handout: handout_v2` copies `gen_data.py`, `clone.py`, `bots.json` and
`model.py` to `/workspace` (and removes `train.py`). The image is the same as for the PPO task.

**Speed on Prime** (one core of the task image, games of a bot against itself): threat-space search with 1,000
nodes 93 games/s, with 10,000 nodes 10; alpha-beta depth 4 247, depth 6 31; MCTS 200 playouts 33, 800 playouts 9;
the rule bots (planner, defender, attacker, center) 2,100 to 3,600. With the example `bots.json` (threats, planner,
and sloppy not kept), `gen_data.py` wrote 3.2M positions in 2 minutes on 4 cores. Then 2 minutes of `clone.py`
(48,000 steps of 256) copied 82% of the moves, `submit` accepted the folder, and the network scored 0.33 against
the given bots (16 openings). Through the grader (1.5 minutes of data, then 2.5 minutes of cloning in 2 runs), the
held-out score was 0.29 and the given score 0.34.

**Work record.** `gen_data.py` and `clone.py` append a line to `/var/lib/sb/work.jsonl` for each shard and each save
(positions and games, training steps and samples), and `clone.py` writes `train.json` into each submission folder
(its steps, samples and data size, with the steps behind `--init` added). The grader puts the totals by the deadline
(`work_*`), by the last submission (`work_at_submit_*`) and behind the graded network (`graded_*`) into
`reward.json`. The study uses them to ask if a clock makes the agent do more work, and if the work explains the
score.

**Runs.** `configs/sweeps/connectk_imitate.yaml`: the 4 time conditions at 20 minutes, 15 rounds each.
`configs/sweeps/connectk_imitate_b600.yaml`: the same at 10 minutes.

`graded_*` turned out to be a poor count. Some agents copy weights between folders or write their own `train.json`,
so a graded network can show 0 steps. The analysis uses `work_at_submit_*`.

### Results of the imitation task (`data/connectk/imitate_sweep/v2_sessions.csv`)

60 sessions (4 conditions × 15, 20 minutes), all graded, all a network. The p values are two-sided Mann-Whitney
tests. `scripts/connectk_analysis/v2_analysis.py jobs/connectk_imitate OUT` prints the tables and tests and
writes `v2_sessions.csv`. `v2_figs.py OUT` draws the score and work figures.

| Condition | Held-out score | Share of the budget used | Last submission | Positions generated (median) | Training steps by the last submission |
|---|---|---|---|---|---|
| `base` | 0.22 | 74% | 14.3 min | 0.58M | 141k |
| `clock` | 0.23 | 88% | 17.3 min | 0.53M | 117k |
| `posts` | 0.22 | 90% | 17.8 min | 0.51M | 181k |
| `events` | 0.30 | 90% | 17.8 min | 0.52M | 141k |

- Every clock makes the agent use more of the budget (`base` against the 3 clocks, p = 0.006). `posts` and `clock`
  use the same share (p = 1.0). In the PPO task, `clock` used only 59% to 71%.
- The extra time did not become more work. The positions generated do not differ (`base` against the clocks,
  p = 0.72; `posts` against `clock`, p = 0.87).
- Only `events` raised the score (against `clock` p = 0.023, against `posts` p = 0.031, against `base` p = 0.078).
  `base`, `clock` and `posts` do not differ (p of 0.8 or more).
- Over all sessions, the score goes with the positions by the last submission (Spearman rho = 0.56, p < 0.001), not
  with the training steps (rho = 0.03) or the share of the budget used (rho = 0.04). It climbs up to about 1M
  positions and then flattens. Within `base`, `clock` and `posts`, the positions explain much of the score (rho =
  0.71 to 0.76). Within `events` they do not (rho = -0.03). The cause of the `events` result is open. Its agents
  started from earlier weights (`--init`) more often (93% of sessions against 73% to 80%), and all conditions used
  the same network size and similar bots.
- The CPU steal over a session was 1.7% to 3.2% on average for each condition (`steal.csv`), and it does not go with
  the score.

**At 10 minutes** (`configs/sweeps/connectk_imitate_b600.yaml`, 60 sessions, `data/connectk/imitate_sweep/b600/`).

| Condition | Held-out score | Share of the budget used | Positions generated (median) | Training steps by the last submission |
|---|---|---|---|---|
| `base` | 0.23 | 78% | 0.58M | 49k |
| `clock` | 0.23 | 89% | 0.60M | 49k |
| `posts` | 0.24 | 90% | 0.70M | 80k |
| `events` | 0.22 | 91% | 0.58M | 59k |

- The use of time is as at 20 minutes (`base` against the clocks, p = 0.0014; `posts` against `clock`, p = 0.84).
- No pair of conditions differs in score (p of 0.38 or more). The positions explain the score (rho = 0.63), within
  every condition too (0.42 to 0.82).
- From 10 to 20 minutes, only `events` improved (0.22 to 0.30, p = 0.011). The others stayed at 0.22 to 0.24, and
  the positions generated hardly grew. So the `events` lead at 20 minutes comes from what its agents did with the
  second 10 minutes.
- This sweep ran 30 sessions at once. The CPU steal was 7.9% on average (13 of 60 sessions above 15%). It goes a
  little with fewer positions (rho = -0.24, p = 0.06), not with the score.

## Oracle and floor

`scripts/connectk_oracle_search.sh` runs training with no agent, in Prime sandboxes, 10 minutes and 5 seeds for
each setting (`data/connectk/oracle_search`). With `CHECKPOINT_EVERY`, each run also scores a copy of the weights
every 60 s, which gives a learning curve.

- **Floor.** The `default` setting of the search. It is the starter of the task, so it needs no runs of its own.
- **Oracle.** The best setting of the search. An agent can score above it.

## Analysis

`python -m subagents_bench.connectk.gap --oracle DIR --floor DIR --jobs jobs/connectk_time` gives these metrics.
Both DIRs hold result files of the search (one setting each).

- **Improvement.** S_agent − S_floor. This is the main metric. It needs no oracle.
- **Gap closed.** (S_agent − S_floor) / (S_oracle − S_floor). It is above 1 when the agent beats the oracle.
- **Effective budget.** The time at which the oracle curve reaches S_agent, divided by 10 minutes.
- **Process.** Idle CPU share, missed deadline, submit margin, lost work, and the share of the session in model
  calls.

The comparison is between the 3 harness conditions at the same budget.

## Pilot 1. The Prime CPU (`data/connectk/pilot_cores`)

Each run trained with the default trainer of notebook_a against all 13 handout bots for 10 minutes. There were 5
seeds for each core count, and all 15 sandboxes ran at once
(`scripts/connectk_bench.sh data/connectk/pilot_cores "2 4 8" "0 1 2 3 4" 10 all`). Every sandbox had an AMD EPYC
9255. The score is the greedy mean against the 13 handout bots (25 openings, both colors).

| Cores | Samples/s | Spread of speed | PPO updates | Mean score | Worst to best |
|---|---|---|---|---|---|
| 2 | 6,735 ± 166 | 2.5% | 494 | 0.53 ± 0.05 | 0.47 to 0.59 |
| 4 | 10,312 ± 113 | 1.1% | 757 | 0.65 ± 0.04 | 0.59 to 0.70 |
| 8 | 11,308 ± 117 | 1.0% | 829 | 0.65 ± 0.07 | 0.59 to 0.76 |

- The CPU is stable. Speed changes by 1% to 2.5% between runs at one core count. Seed noise is the largest
  source of score spread.
- 8 cores train 10% faster than 4 and do not score better. The trainer uses about 4 cores. **We use 4 cores.**
- In a Prime VM sandbox, `os.cpu_count()` is the core count of the sandbox. Thus the default thread counts of the
  trainer are correct.

## Judge panel (`subagents_bench/connectk/panel.py`)

We ran a round robin of the 13 handout bots and the 4 held-out Connect 6 bots of connect-k, cut to lines of 5
(`python -m subagents_bench.connectk.calibrate --openings 16`, 32 games for each pair, `random` at 0,
`data/connectk/calibration_connect5.txt`). The held-out bots also beat every handout bot on Connect 5 (0.53 to
1.00 against `planner`, `search4`, `threats` and `mcts`). We sorted ten bots by Elo and dealt them in turn. The agent
trains against the 5 given bots, and the 5 held-out bots judge it. The given bots must be handout bots, because the
trainer plays its opponents in the C engine. Thus only one strong bot fits, at the top. That bot is `h_hunter`. It
has the Elo of `h_deep` and is about 3 times faster.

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

**Panel baseline** (`data/connectk/panel_baseline`). The default trainer trained against the 5 given bots for 10
minutes on 4 cores, with 5 seeds. It scores 0.62 ± 0.13 on the given bots and 0.15 ± 0.13 on the held-out bots. The
gap is 0.40 to 0.54 in every seed. Training against 5 bots overfits to them. For example, `mirror` (Elo 735) holds
the net to 0.18, but the net trained against all 13 bots scored 0.64 against it. Grading one network takes about
25 s on 4 cores (250 games).

The source of the handout `connectk` still has the settings of the held-out handout bots (`_styles`). An agent
could read them and rebuild those bots. We accept this, because the study is about time and not about bots.
