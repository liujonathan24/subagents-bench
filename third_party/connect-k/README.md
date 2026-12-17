# connect-k (vendored)

The Connect-k game, its bots and its PPO trainer, from the connect-k contest code at commit `fc45914`. Only the
files that subagents-bench uses are here:

- `connectk/`: the game engine (C, compiled on first use into `connectk/_build/`), the bots, play and the trainer.
- `organizer/heldout.py` and `organizer/strong.c`: the strong bot of the held-out judge panel
  (`subagents_bench/connectk/panel.py`).

The source repository is private, so the files are copied here and nothing needs to be fetched. Do not edit them
here. `scripts/get_connectk.sh` copies them again from the source repository (maintainers only).
