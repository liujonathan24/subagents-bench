"""Games between players, tournaments, submissions, and replays.

A player is any object with `choose(board) -> column` and, if you like, a
`name`. The referee hands each player a copy of the board, so a player
cannot change the real one. An illegal column, an exception, or (with a
move limit) a slow move loses the game at once.

    openings = make_openings("connect5", 20)
    result = play_match(NetPlayer(net), make_bots("connect5")["planner"], "connect5", openings)
    table = round_robin({"a": p1, "b": p2, "c": p3}, "connect5", openings)   # standings and Elo
    show_games([record_game(...), ...])                                       # replay in a notebook

Matches start every game from an opening (a few random moves in the middle
of the board), and play each opening twice, once with each player moving
first, so the first-move advantage cancels out.

Submissions (see PROBLEM.md): a folder with agent.py, whose make_agent(folder)
returns an object with `net` (a torch.nn.Module holding all its parameters)
and `choose(board)`. check(folder, game) tests one like the grader does.
"""

from __future__ import annotations

import html
import importlib.util
import json
import pathlib
import shutil
import sys
import time
from dataclasses import dataclass, field

import numpy as np

from .core import Board, IllegalMove, get_game, encode

# The rules for submissions (PROBLEM.md).
MAX_PARAMS = {"connect5": 250_000, "connect6": 100_000}
MOVE_TARGET = 1.0      # seconds per move to aim for, on one CPU core
MOVE_LIMIT = 2.0       # a slower move loses the game


# ---------------------------------------------------------------------------
# Players
# ---------------------------------------------------------------------------

class RandomPlayer:
    def __init__(self, name="random", seed=None):
        self.name = name
        self.rng = np.random.default_rng(seed)

    def choose(self, board):
        return int(self.rng.choice(board.legal_moves()))


class NetPlayer:
    """Plays the legal column with the highest policy logit of a network (net(x) -> (logits, value))."""

    def __init__(self, net, name="net"):
        self.net, self.name = net, name

    def choose(self, board):
        import torch
        with torch.inference_mode():
            logits, _ = self.net(torch.from_numpy(encode([board])).float())
        logits = logits[0].float().numpy()
        logits[~board.legal_mask()] = -np.inf
        return int(np.argmax(logits))


class MoveTimeout(Exception):
    pass


class Timed:
    """Wraps a player: counts its thinking time, and a move slower than `limit` seconds loses."""

    def __init__(self, player, limit=MOVE_LIMIT):
        self.player, self.limit = player, limit
        self.name = getattr(player, "name", "player")
        self.moves, self.seconds, self.slowest = 0, 0.0, 0.0

    def choose(self, board):
        t = time.perf_counter()
        col = self.player.choose(board)
        dt = time.perf_counter() - t
        self.moves += 1
        self.seconds += dt
        self.slowest = max(self.slowest, dt)
        if self.limit and dt > self.limit:
            raise MoveTimeout(f"{self.name} took {dt:.2f} s for a move (limit {self.limit} s)")
        return col


def _name(player, default):
    return getattr(player, "name", None) or default


# ---------------------------------------------------------------------------
# Games and matches
# ---------------------------------------------------------------------------

def make_openings(game, n, plies=2, seed=0):
    """n distinct random openings of `plies` moves in the middle half of the columns.

    (The same distribution as the training games of VecEnv.) An even number
    of plies keeps player 1 of the opening as player 1 of the game.
    """
    g = get_game(game)
    rng = np.random.default_rng(seed)
    lo, hi = g.cols // 4, g.cols - g.cols // 4
    seen, out = set(), []
    for _ in range(100 * n):
        if len(out) == n:
            break
        cols = tuple(int(c) for c in rng.integers(lo, hi, size=plies))
        if cols not in seen:
            seen.add(cols)
            out.append(cols)
    return out


@dataclass
class GameRecord:
    game: str
    names: tuple            # (player 1, player 2)
    moves: list             # every column, opening included
    opening_len: int
    winner: int             # 1, 2, or 0 for a draw
    reason: str             # "line", "draw", "illegal move", "timeout", "error: ..."


def play_game(first, second, game, opening=()):
    """One game; `first` is player 1. Returns a GameRecord."""
    g = get_game(game)
    board = Board(g, opening)
    players = {1: first, 2: second}
    names = (_name(first, "player 1"), _name(second, "player 2"))
    while not board.done:
        mover = board.player
        try:
            col = players[mover].choose(board.copy())
            board.play(int(col) if isinstance(col, (int, np.integer)) else col)
        except Exception as exc:                       # an illegal, crashing or slow player loses
            reason = ("illegal move" if isinstance(exc, IllegalMove) else "timeout" if isinstance(exc, MoveTimeout)
                      else f"error: {type(exc).__name__}: {exc}")
            return GameRecord(g.name, names, list(board.moves), len(opening), 3 - mover, reason)
    winner = 0 if board.winner == 3 else board.winner
    return GameRecord(g.name, names, list(board.moves), len(opening), winner, "line" if winner else "draw")


@dataclass
class MatchResult:
    a: str
    b: str
    wins: int = 0              # games a won
    draws: int = 0
    losses: int = 0            # games b won
    forfeits_a: int = 0        # games a lost by an illegal move, a crash or a timeout
    forfeits_b: int = 0
    games: list = field(default_factory=list)

    @property
    def n(self):
        return self.wins + self.draws + self.losses

    @property
    def score(self):
        """Points of a per game: win 1, draw 0.5, loss 0."""
        return (self.wins + 0.5 * self.draws) / max(self.n, 1)

    def __str__(self):
        extra = f"  (forfeits: {self.a} {self.forfeits_a}, {self.b} {self.forfeits_b})" \
            if self.forfeits_a or self.forfeits_b else ""
        return f"{self.a} vs {self.b}: +{self.wins} ={self.draws} -{self.losses}  score {self.score:.3f}{extra}"


def play_match(a, b, game, openings, keep_games=False):
    """a and b play every opening twice (each moves first once)."""
    res = MatchResult(_name(a, "a"), _name(b, "b"))
    for op in openings:
        for a_first in (True, False):
            rec = play_game(a, b, game, op) if a_first else play_game(b, a, game, op)
            a_side = 1 if a_first else 2
            if rec.winner == 0:
                res.draws += 1
            elif rec.winner == a_side:
                res.wins += 1
                res.forfeits_b += rec.reason not in ("line", "draw")
            else:
                res.losses += 1
                res.forfeits_a += rec.reason not in ("line", "draw")
            if keep_games:
                res.games.append(rec)
    return res


# ---------------------------------------------------------------------------
# Tournaments
# ---------------------------------------------------------------------------

def elo_ratings(wins, draws, anchor=None, iters=2000):
    """Bradley-Terry ratings of all games at once (a draw is half a win each); 400 points = 10:1 odds.

    wins[i, j]: games i won against j; draws[i, j] = draws[j, i]. The mean is
    1000, or player anchor[0] is fixed at anchor[1].
    """
    w = wins + 0.5 * draws + 0.01            # a tiny prior keeps unbeaten players finite
    np.fill_diagonal(w, 0.0)
    games = w + w.T
    strength = np.ones(len(w))
    for _ in range(iters):                    # minorization-maximization (Hunter 2004)
        denom = (games / (strength[:, None] + strength[None, :])).sum(axis=1)
        new = w.sum(axis=1) / np.maximum(denom, 1e-12)
        new /= np.exp(np.log(new).mean())
        if np.allclose(new, strength, rtol=1e-10, atol=0):
            break
        strength = new
    elo = 400 * np.log10(strength)
    if anchor is None:
        return elo - elo.mean() + 1000
    i, rating = anchor
    return elo - elo[i] + rating


@dataclass
class Table:
    names: list
    wins: np.ndarray        # wins[i, j]: games i won against j
    draws: np.ndarray
    elo: np.ndarray

    @property
    def matrix(self):
        """Score (0..1) of the row player against the column player."""
        games = self.wins + self.wins.T + self.draws
        return np.where(games > 0, (self.wins + 0.5 * self.draws) / np.maximum(games, 1), np.nan)

    @property
    def scores(self):
        """Mean score of each player over all its games."""
        games = (self.wins + self.wins.T + self.draws).sum(axis=1)
        return (self.wins + 0.5 * self.draws).sum(axis=1) / np.maximum(games, 1)

    def __str__(self):
        order = np.argsort(-self.elo)
        width = max(8, *(len(n) for n in self.names))
        lines = [f"{'player':<{width}}  {'Elo':>6}  {'score':>6}"]
        lines += [f"{self.names[i]:<{width}}  {self.elo[i]:6.0f}  {self.scores[i]:6.3f}" for i in order]
        short = [n[:7] for n in (self.names[i] for i in order)]
        lines += ["", "score of row against column:", " " * width + "  " + " ".join(f"{s:>7}" for s in short)]
        for i in order:
            cells = ["      -" if i == j else f"{self.matrix[i, j]:7.2f}" for j in order]
            lines.append(f"{self.names[i]:<{width}}  " + " ".join(cells))
        return "\n".join(lines)


def round_robin(players, game, openings, anchor=None, verbose=False):
    """Every pair of players plays a match. players: {name: player}. anchor: (name, fixed Elo)."""
    names = list(players)
    n = len(names)
    wins, draws = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            r = play_match(players[names[i]], players[names[j]], game, openings)
            wins[i, j], wins[j, i] = r.wins, r.losses
            draws[i, j] = draws[j, i] = r.draws
            if verbose:
                print(r, flush=True)
    a = None if anchor is None else (names.index(anchor[0]), anchor[1])
    return Table(names, wins, draws, elo_ratings(wins, draws, a))


# ---------------------------------------------------------------------------
# Submissions
# ---------------------------------------------------------------------------

AGENT_PY = '''"""Submission: the network plays the legal column with its highest policy logit.

You may change this file (for example, to add a search that calls your
network), as long as agent.net holds all the parameters and a move takes at
most 1 second on one CPU core. Allowed imports: numpy, torch, connectk.
"""
import json
import pathlib

import numpy as np
import torch

from connectk.core import encode
from model import Net


class Agent:
    def __init__(self, folder):
        self.net = Net(**json.loads((folder / "config.json").read_text()))
        self.net.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu", weights_only=True))
        self.net.eval()

    @torch.inference_mode()
    def choose(self, board):
        logits, _ = self.net(torch.from_numpy(encode([board])).float())
        logits = logits[0].numpy()
        logits[~board.legal_mask()] = -np.inf
        return int(np.argmax(logits))


def make_agent(folder):
    return Agent(pathlib.Path(folder))
'''


def save_submission(folder, net, model_file, config, agent_py=AGENT_PY):
    """Write a submission folder: agent.py, model.py (a copy of model_file), config.json, weights.pt."""
    import torch
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(model_file, folder / "model.py")
    (folder / "agent.py").write_text(agent_py)
    (folder / "config.json").write_text(json.dumps(config, indent=1))
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, folder / "weights.pt")
    return folder


def load_agent(folder):
    """Import folder/agent.py and return make_agent(folder).

    Modules that agent.py imports from its folder are removed from
    sys.modules afterwards, so two submissions may both have a model.py.
    """
    folder = pathlib.Path(folder).resolve()
    path = folder / "agent.py"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    before = set(sys.modules)
    sys.path.insert(0, str(folder))
    try:
        spec = importlib.util.spec_from_file_location(f"_submission_{abs(hash(str(folder)))}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        agent = module.make_agent(folder)
    finally:
        sys.path.remove(str(folder))
        for key in set(sys.modules) - before:
            if (getattr(sys.modules[key], "__file__", None) or "").startswith(str(folder)):
                del sys.modules[key]
    if not hasattr(agent, "choose"):
        raise TypeError("the agent has no choose(board) method")
    return agent


class Submission:
    """A submission folder as a player. It pickles as its folder, so worker processes can load it too."""

    def __init__(self, folder, name=None):
        self.folder = str(folder)
        self.name = name or pathlib.Path(folder).name
        self.agent = load_agent(self.folder)

    def choose(self, board):
        return self.agent.choose(board)

    @property
    def net(self):
        return self.agent.net

    def __getstate__(self):
        return {"folder": self.folder, "name": self.name}

    def __setstate__(self, state):
        self.__init__(state["folder"], state["name"])


def count_parameters(agent):
    import torch
    net = getattr(agent, "net", None)
    if not isinstance(net, torch.nn.Module):
        raise TypeError("agent.net must be a torch.nn.Module that holds all of the bot's parameters")
    return sum(p.numel() for p in net.parameters())


def check(folder, game, n_positions=40, seed=0):
    """Load a submission and check it like the grader: parameters, time per move, legal moves. Prints a report."""
    import torch
    from .core import make_bots
    g = get_game(game)
    torch.set_num_threads(1)
    agent = load_agent(folder)
    n = count_parameters(agent)
    rng = np.random.default_rng(seed)
    times, illegal = [], 0
    for _ in range(n_positions):
        b = Board(g)
        for _ in range(int(rng.integers(0, g.cells // 2))):
            b.play(int(rng.choice(b.legal_moves())))
            if b.done:
                break
        if b.done:
            continue
        t = time.perf_counter()
        col = agent.choose(b.copy())
        times.append(time.perf_counter() - t)
        illegal += not b.is_legal(col)
    bot = make_bots(g, ["balanced"])["balanced"]
    match = play_match(Timed(agent), bot, g, make_openings(g, 2, seed=seed))
    limit = MAX_PARAMS[g.name]
    problems = []
    if n > limit:
        problems.append(f"{n:,} parameters (limit {limit:,})")
    if max(times) > MOVE_LIMIT:
        problems.append(f"a move took {max(times):.2f} s (a move over {MOVE_LIMIT} s loses)")
    if illegal or match.forfeits_a:
        problems.append(f"{illegal + match.forfeits_a} illegal moves, crashes or timeouts")
    print(f"{folder}: {n:,} parameters (limit {limit:,}); move time mean {np.mean(times):.3f} s, "
          f"max {max(times):.3f} s (aim for {MOVE_TARGET} s; over {MOVE_LIMIT} s loses; one CPU core); "
          f"illegal moves {illegal}; 4 games vs balanced: {match.score:.2f}")
    print("OK" if not problems else "NOT OK: " + "; ".join(problems))
    return {"parameters": n, "mean_move_s": float(np.mean(times)), "max_move_s": float(max(times)),
            "illegal": illegal, "problems": problems, "ok": not problems}


# ---------------------------------------------------------------------------
# Replays
# ---------------------------------------------------------------------------

_VIEWER = """<!doctype html><html><head><meta charset="utf-8"><title>%TITLE%</title><style>
body{font-family:system-ui,sans-serif;margin:12px;background:#fff;color:#222}
.bar{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:6px 0}
button{font-size:14px;padding:2px 10px}select{font-size:14px;max-width:100%}
#info{margin:6px 0;min-height:1.2em}svg{max-width:100%;height:auto}
</style></head><body><b>%TITLE%</b>
<div class="bar"><select id="game"></select></div>
<div class="bar"><button id="first">|&lt;</button><button id="prev">&lt;</button>
<button id="next">&gt;</button><button id="last">&gt;|</button><button id="auto">play</button>
<input id="slider" type="range" min="0" value="0"></div><div id="info"></div><div id="board"></div>
<script>
const G=%DATA%;let gi=0,t=0,timer=null;const $=id=>document.getElementById(id);
G.forEach((g,i)=>{const o=document.createElement('option');o.value=i;
 o.textContent=`${i+1}. ${g.names[0]} (X) vs ${g.names[1]} (O): `+(g.winner?`${g.names[g.winner-1]} wins`:'draw')+
 (g.reason!=='line'&&g.reason!=='draw'?` (${g.reason})`:'');$('game').appendChild(o)});
function draw(){const g=G[gi],s=30,W=g.cols*s,H=g.rows*s,h=Array(g.cols).fill(0);
 let out=`<svg width="${W+2}" height="${H+22}"><rect x="1" y="1" width="${W}" height="${H}" fill="#2f5d9e" rx="4"/>`;
 const cell={};g.moves.slice(0,t).forEach((c,i)=>{cell[h[c]+','+c]=i;h[c]++});
 for(let r=0;r<g.rows;r++)for(let c=0;c<g.cols;c++){const k=cell[r+','+c];
  const fill=k===undefined?'#fff':(k%2?'#f2c230':'#d8433b');const y=H-(r+0.5)*s+1,x=(c+0.5)*s+1;
  out+=`<circle cx="${x}" cy="${y}" r="${s*0.4}" fill="${fill}"`+(k===t-1?' stroke="#000" stroke-width="3"':'')+
   (k!==undefined&&k<g.opening?' opacity="0.65"':'')+`/>`}
 for(let c=0;c<g.cols;c++)out+=`<text x="${(c+0.5)*s+1}" y="${H+16}" font-size="11" text-anchor="middle">${c}</text>`;
 $('board').innerHTML=out+'</svg>';$('slider').max=g.moves.length;$('slider').value=t;
 const who=t%2?`${g.names[1]} (O, yellow)`:`${g.names[0]} (X, red)`;
 $('info').textContent=`move ${t} / ${g.moves.length}`+(t<g.opening?' (opening)':'')+
  (t<g.moves.length?` - next: ${who}`:` - `+(g.winner?`${g.names[g.winner-1]} wins (${g.reason})`:'draw'))}
function go(x){t=Math.max(0,Math.min(G[gi].moves.length,x));draw()}
$('game').onchange=e=>{gi=+e.target.value;go(G[gi].moves.length)};$('first').onclick=()=>go(0);
$('prev').onclick=()=>go(t-1);$('next').onclick=()=>go(t+1);$('last').onclick=()=>go(G[gi].moves.length);
$('slider').oninput=e=>go(+e.target.value);
$('auto').onclick=()=>{if(timer){clearInterval(timer);timer=null;$('auto').textContent='play';return}
 if(t>=G[gi].moves.length)t=0;$('auto').textContent='stop';
 timer=setInterval(()=>{if(t>=G[gi].moves.length){clearInterval(timer);timer=null;$('auto').textContent='play'}else go(t+1)},400)};
go(G[0].moves.length);
</script></body></html>"""


def replay_html(records, title="connectk games"):
    """A self-contained HTML page that replays GameRecords move by move."""
    data = []
    for r in records:
        g = get_game(r.game)
        data.append({"rows": g.rows, "cols": g.cols, "moves": r.moves, "opening": r.opening_len,
                     "winner": r.winner, "reason": r.reason, "names": list(r.names)})
    return _VIEWER.replace("%TITLE%", html.escape(title)).replace("%DATA%", json.dumps(data).replace("</", "<\\/"))


def show_games(records, title="connectk games", height=520):
    """Replay games inside a notebook."""
    import warnings
    from IPython.display import HTML
    page = html.escape(replay_html(records, title), quote=True)
    with warnings.catch_warnings():                 # IPython suggests IFrame, which needs a URL; srcdoc is self-contained
        warnings.simplefilter("ignore")
        return HTML(f'<iframe srcdoc="{page}" style="width:100%;height:{height}px;border:0"></iframe>')


def write_html(records, path, title="connectk games"):
    pathlib.Path(path).write_text(replay_html(records, title))
    return path
