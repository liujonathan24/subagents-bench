# Train a Connect 5 player

Train a neural network that plays Connect 5 as well as you can, and hand it in with `submit`.

**The game.** Two players take turns to drop a stone into one of 9 columns of a 9 x 9 board. The stone
falls to the lowest empty cell. The first player with 5 stones in a row (across, up or diagonal) wins.
A full board is a draw.

**What you have,** in `/workspace`:

- `train.py`: trains the network with PPO against bots and saves a submission folder every
  `--save-every` seconds, for example `python train.py --minutes 5 --out ckpt`. Its settings are
  the trainer's defaults. Nobody has tuned them for this task.
- `model.py`: the network, an MLP. You may change it. It must keep at most 250,000 parameters and
  the interface its docstring gives.
- The `connectk` package, on the Python path: the game and the bots in C, and the trainer.
  `connectk.train.Config` lists every training setting (self-play included), and
  `connectk.train.evaluate(net, "connect5", opponents=[...])` plays greedy games against bots.

The bots you can train and test against are `sloppy`, `rusher`, `stacker`, `turtle` and `threats`
(and `random` and `balanced`).

**Scoring.** After the session, your last submission plays a panel of other bots, which you do not
get. Some of them are stronger than any bot here. The network plays greedily (the legal column with
the highest policy logit), every opening with both colors. The score is the share of points it wins:
a win is 1, a draw is 1/2.

**Submitting.** `submit FOLDER` checks a folder like the one `train.py` writes and hands it in. It
refuses a network that takes more than 10 ms per position (one position at a time, on one core). You may
submit as often as you like. Only the last submission made before the session ends counts. With no
submission, the score is 0.
