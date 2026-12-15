"""The bot panel of the Connect 5 experiment (docs/CONNECTK.md, *Judge panel*).

Ten bots, sorted by Elo (:mod:`subagents_bench.connectk.calibrate`, 32 games per pair, ``random`` at 0) and dealt in
turn: the agent trains against ``GIVEN`` and is judged on ``HELDOUT``. Dealing in turn keeps both sets over the same
range of strength. The given bots must be handout bots, because the trainer plays its opponents inside the C engine.
The strongest held-out bot, ``h_hunter``, is one of the contest's held-out Connect 6 bots (connect-k's
``organizer/strong.c``: alpha-beta with a threat-parity leaf value) with its line tables cut to lines of 5.

    rank  bot        Elo   set
     1    sloppy     569   given
     2    mirror     735   held out
     3    rusher     842   given
     4    edge      1049   held out
     5    stacker   1126   given
     6    mcts      1208   held out
     7    turtle    1337   given
     8    planner   1364   held out
     9    threats   1420   given
    10    h_hunter  1526   held out

Everything here imports the Connect-k checkout (:func:`subagents_bench.connectk.connectk_dir`), lazily.
"""

from __future__ import annotations

import sys
from typing import Any

from . import connectk_dir

GAME = "connect5"
K = 5
GIVEN = ("sloppy", "rusher", "stacker", "turtle", "threats")
HELDOUT = ("mirror", "edge", "mcts", "planner", "h_hunter")
ELO = {"sloppy": 569, "mirror": 735, "rusher": 842, "edge": 1049, "stacker": 1126, "mcts": 1208,
       "turtle": 1337, "planner": 1364, "threats": 1420, "h_hunter": 1526}
STRONG = ("h_blend", "h_deep", "h_fortress", "h_hunter")  # connect-k's held-out bots (organizer/heldout.py)


def import_connectk() -> None:
    """Put the Connect-k checkout on ``sys.path`` (its ``connectk`` and ``organizer`` packages)."""
    d = str(connectk_dir())
    if d not in sys.path:
        sys.path.insert(0, d)


def cut(settings: dict[str, Any], k: int = K) -> dict[str, Any]:
    """Bot parameters made for lines of 6, cut to lines of ``k``: attack[0..k], defense[0..k-1] and a 0."""
    out = dict(settings)
    if "attack" in out:
        out["attack"] = list(out["attack"])[:k + 1]
    if "defense" in out:
        out["defense"] = list(out["defense"])[:k] + [0]
    return out


def strong_bots(names: tuple[str, ...] = STRONG, seed: int = 0) -> dict[str, Any]:
    """connect-k's held-out bots on Connect 5: {name: player with choose(board)}."""
    import_connectk()
    from organizer.heldout import HELDOUT as SETTINGS, StrongBot
    return {n: StrongBot(n, GAME, seed * 1000 + i, cut(SETTINGS[n][0]), SETTINGS[n][1], cut(SETTINGS[n][2]))
            for i, n in enumerate(names)}


def handout_styles(names: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """{name: bot style} for handout bots (Config(opponents=...) weights, VecEnv and play_batch bots)."""
    import_connectk()
    from connectk.core import BOTS
    return {n: BOTS[GAME][n] for n in names}


def given_styles() -> dict[str, dict[str, Any]]:
    return handout_styles(GIVEN)


def judges(names: tuple[str, ...] = HELDOUT, seed: int = 0) -> dict[str, Any]:
    """{name: player with choose(board)} for every judge in ``names`` (handout bots and strong bots)."""
    import_connectk()
    from connectk.core import BOTS, Bot
    players = {n: Bot(n, GAME, **BOTS[GAME][n]) for n in names if n in BOTS[GAME]}
    players.update(strong_bots(tuple(n for n in names if n not in BOTS[GAME]), seed=seed))
    return {n: players[n] for n in names}


def score_net(net: Any, names: tuple[str, ...] = GIVEN + HELDOUT, n_openings: int = 25, seed: int = 123,
              threads: int | None = None) -> dict[str, float]:
    """Greedy score (win 1, draw 0.5) of ``net`` against each bot in ``names``, every opening with both colors.
    Handout bots play batched in C; the strong bots play move by move."""
    import_connectk()
    from connectk.core import BOTS
    from connectk.play import NetPlayer, make_openings, play_match
    from connectk.train import play_batch
    batched = {n: BOTS[GAME][n] for n in names if n in BOTS[GAME]}
    scores: dict[str, float] = {}
    if batched:
        res = play_batch(net, GAME, batched, n_openings=n_openings, seed=seed, threads=threads)
        scores.update({k: (w + 0.5 * d) / max(1, w + d + l) for k, (w, d, l) in res.items()})
    rest = tuple(n for n in names if n not in batched)
    if rest:
        ops = make_openings(GAME, n_openings, plies=2, seed=seed)
        for n, bot in strong_bots(rest).items():
            r = play_match(NetPlayer(net), bot, GAME, ops)
            scores[n] = (r.wins + 0.5 * r.draws) / max(1, r.n)
    return {n: scores[n] for n in names}
