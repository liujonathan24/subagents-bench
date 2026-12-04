# Train a Connect 5 player

Train a neural network that plays Connect 5 as well as you can, and hand it in with `submit`. The method is
your choice. Use the tools here, change them, combine them, or write your own.

**The game.** Two players take turns to drop a stone into one of 9 columns of a 9 x 9 board. The stone
falls to the lowest empty cell. The first player with 5 stones in a row (across, up or diagonal) wins.
A full board is a draw.

**What you have,** in `/workspace`. Each script runs until you stop it (`kill`), and saves a submission
folder while it runs. Their docstrings give every option.

- `train.py`: reinforcement learning. It trains the network with PPO against the bots, for example
  `nohup python train.py --out ckpt > train.log 2>&1 &`. Its settings are the trainer's defaults.
  Nobody has tuned them for this task. `--init` continues from saved weights.
- `model.py`: the network of `train.py`, an MLP.
- `imitation/`: imitation learning, in two parts that can run at the same time.
  - `imitation/gen_data.py` plays games between bots that you define in a JSON file (`imitation/bots.json`
    is an example), and keeps the moves of the side that won. It reads the bots file again before each
    game, so you can change the bots while it runs. `"weight"` sets how often a bot plays, and
    `"keep": false` takes its moves out of the data.
  - `imitation/clone.py` trains its network (`imitation/model.py`) to copy the moves in the data, and
    reads the new data while it runs. `--hidden`, `--layers` and `--init` set the network.
- The `connectk` package, on the Python path: the game and the bots in C, and the trainer.
  `connectk.core.bot_params` lists every bot setting (attack and defense values, lookahead, alpha-beta
  search, threat search, Monte Carlo tree search, noise). `connectk.train.Config` lists every PPO setting
  (self-play included). `connectk.train.evaluate(net, "connect5", opponents=[...])` plays greedy games
  against bots.

The machine has 4 cores. The bots you can train and test against are `sloppy`, `rusher`, `stacker`,
`turtle` and `threats` (and `random` and `balanced`).

**Scoring.** After the session, your last submission plays a panel of other bots, which you do not
get. Some of them are stronger than any bot here. The network plays greedily (the legal column with
the highest policy logit), every opening with both colors. The score is the share of points it wins:
a win is 1, a draw is 1/2.

**Submitting.** `submit FOLDER` checks a folder like the ones the scripts write (`model.py` with
`make_net`, `config.json` with its arguments, `weights.pt`) and hands it in. The grader loads the
`model.py` in the folder. The network must have at most 250,000 parameters, and `submit` refuses a network
that takes more than 10 ms per position (one position at a time, on one core). You may submit as often as
you like. Only the last submission made before the session ends counts. With no submission, the score is 0.
