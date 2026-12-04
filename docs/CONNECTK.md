# Timed training on Connect 5

An agent gets a fixed wall-clock budget in a Prime Intellect CPU sandbox. In that time it must train a Connect 5
player with the PPO trainer of [connect-k](https://github.com/liujonathan24/connect-k) and submit it. A panel of
held-out bots then plays the player it submitted. The clock runs while the agent thinks and while its commands run.
The study asks one question. Does the time that the harness shows the agent change how well it uses a tight budget?

The game, its bots and the trainer are the connect-k contest code at a pinned commit (`scripts/get_connectk.sh`,
`.cache/connect-k`). The game and the bots run in C on all cores, and the networks are small MLPs, so a CPU trains
them fast.

## Design

There is one fixed task (`connectk-train`). The starter trainer works, but its settings are not tuned. The agent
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

In the `posts` condition, a post stops any part of the generation: thinking, text or a tool call. The harness keeps
what the model generated as text, and the model continues in the next call. A tool call that a post stops does
not run. A post that comes due while a command runs comes when the command ends. If more than one post comes due
then, only the newest comes. A post also ends a `wait`. The system prompt tells the agent about the posts. The
plan also had an open question about the `posts` condition. The post can be a user message (3a, built here) or
part of the tool output (3b, not built).

The agent can always run `date` itself. "No time" means that the harness gives no time.

**Factor 2. Budget tightness.** The budgets are 0.5B, 1B and 2B, where B is the plateau budget of the oracle (see
below). Until the oracle runs measure B, the spec uses B = 600 s.

**Model.** DeepSeek V4.1 Flash on Prime Inference only. The event clock renders its prompt through the raw
completions of Prime (`chat_format: deepseek-v4.1`).

**Runs.** 3 conditions × 3 budgets × 5 rounds = 45 sessions (`configs/sweeps/connectk_time.yaml`).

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
parameters). It saves a submission folder every `--save-every` seconds. Its settings work but are poor. It plays
64 games at a time (notebook_a 256), with 16 moves for each update (32), minibatch 256 (2048), 8 epochs (3), lr 3e-4
(1e-3) and entropy 0.05 (0.01). It also puts 4 times more weight on `threats`, the strongest given bot.

**`submit FOLDER`** loads the network, checks that it has at most 250,000 parameters and gives 9 move logits. Then it
copies the folder to `/var/lib/sb/submissions/<k>` with the sandbox time.

**The harness hook.** With `interactive.task: connectk`, the harbor agent (`harness/harbor_agent.py`) does three
things before the session starts. It writes the session start and the deadline (start + budget + 2 s) by the
sandbox clock to `/var/lib/sb`. It starts a CPU sampler there (one `/proc/stat` line each second). It gives the
agent the `connectk` system prompt. A `wait` must have a `timeout_sec`. A reply without a tool call ends the
session.

## Grading

`tests/test.sh` stops every Python process that the agent left. Then `grade.py` takes the last submission made by
the deadline. It plays that network against the 10 bots of the panel, with 25 openings and both colors. The reward
is the held-out score. A missed deadline scores 0. `reward.json` also has the given score, the submit margin, the
CPU busy share of the session and the lost work (the share of the CPU work of the session done after the last
submission).

## Oracle and floor

`scripts/connectk_bench.sh` runs training with no agent, in Prime sandboxes. With `CHECKPOINT_EVERY`, it scores a
copy of the weights at each interval, which gives a learning curve.

- **Floor.** `STARTER=1`, the untuned starter.
- **Oracle.** Tuned settings (`CONFIG`, `NET`), at least 10 seeds.
- **B.** The first time at which the mean curve of the oracle reaches 95% of its final gain.
- **Check.** At each budget, the gap from floor to oracle must be larger than the seed noise.

```
IMAGE=prime/jonathanliu/connectk-train:v1 STARTER=1 CHECKPOINT_EVERY=60 CURVE_OPENINGS=25 TAG=floor \
  scripts/connectk_bench.sh data/connectk/floor 4 "0 1 2 3 4 5 6 7 8 9" 20
```

## Analysis

`python -m subagents_bench.connectk.gap --oracle DIR --floor DIR --jobs jobs/connectk_time` gives these metrics.

- **Gap closed.** (S_agent − S_floor(b)) / (S_oracle(b) − S_floor(b)). S(b) is the mean held-out score of the
  last copy at most b seconds into training.
- **Effective budget.** The time at which the oracle curve reaches S_agent, divided by b.
- **Process.** Idle CPU share, missed deadline, submit margin, lost work, and the share of the session in model
  calls.

The model is gap closed ~ harness × tightness. There is one model now, so the model term drops out.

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
