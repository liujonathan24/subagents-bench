# Train a Connect 5 player by imitation

Train a neural network that plays Connect 5 as well as you can, and hand it in with `submit`.

**The game.** Two players take turns to drop a stone into one of 9 columns of a 9 x 9 board. The stone
falls to the lowest empty cell. The first player with 5 stones in a row (across, up or diagonal) wins.
A full board is a draw.

**The method** has two steps. Do them in this order. You decide how to split your time between them.

1. **Make bots and play them against each other.** A bot is a set of settings for the rule-based
   player of the engine. Write the bots you choose into a JSON file, then run `gen_data.py`. It plays
   games between your bots on all cores and keeps the moves of the side that won (winners-only data).
2. **Imitation learning.** Run `clone.py`. It trains the network to play the moves in your data.

**What you have,** in `/workspace`:

- `gen_data.py`: step 1, for example `python gen_data.py --bots bots.json --out data --minutes 4`. It
  writes the data to `data/` while it runs. Its docstring gives every option.
- `clone.py`: step 2, for example `python clone.py --data data --minutes 4 --out ckpt`. It saves a
  submission folder to `ckpt/` every 30 s and at the end. It reads new data at each save, so it can run
  while `gen_data.py` still runs. `--hidden` and `--layers` set the size of the network.
- `bots.json`: an example with 3 bots.
- `model.py`: the network, an MLP. The grader uses this file as it is, with your weights and your
  `--hidden` and `--layers`. A change to it has no effect on the score.
- The `connectk` package, on the Python path: the game and the bots in C.
  `connectk.core.bot_params` lists every bot setting, and `connectk.train.evaluate(net, "connect5",
  opponents=[...])` plays greedy games against bots.

**Bot settings** (keyword arguments of `connectk.core.bot_params`). `attack[n]` is the value of a line
with n of the bot's stones and none of the opponent's. `defense[n]` is the value of spoiling a line with
n opponent stones. `center` prefers the middle columns. `lookahead` looks one move ahead for the
opponent's reply. `depth` and `max_nodes` set an alpha-beta search, and `vcf` a search for a win by
threats. `playouts` sets Monte Carlo tree search. `epsilon`, `temperature` and `noise` add randomness.
Add `"keep": false` to a bot whose moves you do not want in the data (a weak bot that only gives the
others games).

**Ideas for bots.** Choose some of these, or make your own. Strong bots give better moves to copy.
Different bots give more varied positions. Slow bots give fewer games in the same time.

- A threat-space searcher: `depth` 60, `max_nodes` 1,000 to 10,000, `vcf` 10.
- An alpha-beta searcher: `depth` 4 to 6, `max_nodes` 20,000.
- A Monte Carlo tree search bot: `playouts` 200 to 800, `vcf` 10.
- A planner: `lookahead` 0.8, `defense` a little above `attack`.
- A defender: `defense` 3 times `attack`.
- An attacker: steep `attack` values (for example 0, 1, 8, 64, 512, 4096).
- A center player: `center` 4 or more.
- A noisy copy of a strong bot (`temperature` 0.3, or `epsilon` 0.05), for more varied games.
- Weak opponents with `"keep": false` (for example `epsilon` 0.3), so that the strong bots win often.

The bots you can test against are `sloppy`, `rusher`, `stacker`, `turtle` and `threats` (and `random`
and `balanced`).

**Scoring.** After the session, your last submission plays a panel of other bots, which you do not
get. Some of them are stronger than any bot here. The network plays greedily (the legal column with
the highest policy logit), every opening with both colors. The score is the share of points it wins:
a win is 1, a draw is 1/2.

**Submitting.** `submit FOLDER` checks a folder like the one `clone.py` writes and hands it in. It loads
`weights.pt` and `config.json` into the network of `model.py`. You may submit as often as you like.
Only the last submission made before the session ends counts. With no submission, the score is 0.
