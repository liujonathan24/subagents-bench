"""The game, the network input, the bots, and many games at once.

Everything here that must be fast runs in C (engine.c). This file builds the
C library on first use, and wraps it:

    Board        one position, for play and for submissions (pure Python)
    encode       network input planes for a list of Boards
    Bot          a rule-based opponent; BOTS[game] lists the bots you get
    VecEnv       n games of a learner against opponents, stepped in C

The two games:

    Connect 5   9 columns x  9 rows, 5 in a row   (Part a)
    Connect 6  13 columns x 13 rows, 6 in a row   (Part b)

Stones fall to the lowest empty cell of a column. Row 0 is the bottom row.
Players are 1 (moves first) and 2.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


# ---------------------------------------------------------------------------
# Games
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Game:
    name: str
    rows: int
    cols: int
    k: int

    @property
    def cells(self):
        return self.rows * self.cols

    def __str__(self):
        return f"{self.name} ({self.cols} columns x {self.rows} rows, {self.k} in a row)"


CONNECT4 = Game("connect4", 6, 7, 4)          # for tests only
CONNECT5 = Game("connect5", 9, 9, 5)
CONNECT6 = Game("connect6", 13, 13, 6)
GAMES = {g.name: g for g in (CONNECT4, CONNECT5, CONNECT6)}


def get_game(game) -> Game:
    """A Game from a Game or its name."""
    return game if isinstance(game, Game) else GAMES[game]


# The network input: N_PLANES planes of rows x cols, from the view of the side to move.
PLANES = (
    "mine",            # my stones
    "theirs",          # the opponent's stones
    "playable",        # the lowest empty cell of each column
    "my_threats",      # empty cells where my stone would complete a line
    "their_threats",   # empty cells where the opponent's stone would complete a line
    "board",           # all ones (so zero padding shows the edge of the board)
    "first",           # all ones if I moved first in this game
)
N_PLANES = len(PLANES)


# ---------------------------------------------------------------------------
# The C library
# ---------------------------------------------------------------------------

_SRC = pathlib.Path(__file__).with_name("engine.c")


class BotParams(ctypes.Structure):
    """Mirror of BotParams in engine.c (see section 4 there for what each field does)."""
    _fields_ = [(name, ctypes.c_float * 8) for name in ("attack", "defense")] + \
               [(name, ctypes.c_float) for name in ("center", "stack", "low", "mirror", "follow", "p_win", "p_block",
                                                    "avoid_gift", "lookahead", "epsilon", "temperature", "noise",
                                                    "defense_ratio")] + \
               [("depth", ctypes.c_int32), ("max_nodes", ctypes.c_int32), ("vcf", ctypes.c_int32),
                ("playouts", ctypes.c_int32), ("uct", ctypes.c_float)]


def _build_dir():
    """A writable folder for the compiled library: next to the code, else the user's cache."""
    for d in (pathlib.Path(__file__).with_name("_build"),
              pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache")) / "connectk"):
        try:
            d.mkdir(parents=True, exist_ok=True)
            probe = d / f".probe{os.getpid()}"
            probe.write_text("")
            probe.unlink()
            return d
        except OSError:
            continue
    return pathlib.Path(tempfile.mkdtemp(prefix="connectk"))


def _compile(game: Game, src_path=_SRC) -> pathlib.Path:
    """Compile engine.c (or a file that includes it) for one board size, once; cached by source hash."""
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        raise RuntimeError("connectk needs a C compiler (cc, gcc or clang). On macOS run `xcode-select --install`; "
                           "on Debian/Ubuntu `apt install build-essential`; on Windows use WSL or Google Colab.")
    src_path = pathlib.Path(src_path)
    src = src_path.read_bytes() + _SRC.read_bytes()
    dims = [f"-DROWS={game.rows}", f"-DCOLS={game.cols}", f"-DK={game.k}"]
    base = ["-O3", "-std=c11", "-shared", "-fPIC", "-fvisibility=hidden", f"-I{_SRC.parent}", *dims]
    tag = hashlib.sha1(src + " ".join(base).encode() + platform.machine().encode()).hexdigest()[:12]
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    out = _build_dir() / f"{src_path.stem}_{game.rows}x{game.cols}k{game.k}_{tag}{ext}"
    if out.exists():
        return out
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    errors = []
    for arch in (["-march=native"], ["-mcpu=native"], []):         # fastest first; fall back if unsupported
        cmd = [cc, *base, *arch, str(src_path), "-o", str(tmp), "-lm", "-lpthread"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            os.replace(tmp, out)                                       # atomic: safe with parallel imports
            return out
        errors.append(" ".join(cmd) + "\n" + r.stderr)
    raise RuntimeError(f"could not compile {src_path}:\n" + "\n".join(errors))


_P = ctypes.c_void_p


@lru_cache(maxsize=None)
def lib(game) -> ctypes.CDLL:
    """The C library for a game, compiled on first use."""
    game = get_game(game)
    so = ctypes.CDLL(str(_compile(game)))
    sig = {
        "ck_info": (None, [_P]),
        "ck_init": (None, []),
        "ck_encode": (None, [_P, _P, ctypes.c_int32, _P]),
        "ck_bot_move": (ctypes.c_int32, [_P, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(BotParams), _P]),
        "ck_winner": (ctypes.c_int32, [_P]),
        "env_new": (_P, [ctypes.c_int32, ctypes.c_uint64, ctypes.c_int32]),
        "env_free": (None, [_P]),
        "env_set_opponents": (None, [_P, _P, ctypes.c_int32, _P, ctypes.c_int32]),
        "env_set_options": (None, [_P, ctypes.c_int32, ctypes.c_int32]),
        "env_reset_all": (None, [_P]),
        "env_reset_game": (None, [_P, ctypes.c_int32, _P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]),
        "env_step": (None, [_P, _P]),
        "env_waiting": (ctypes.c_int32, [_P, _P, _P, _P, _P]),
        "env_step_external": (None, [_P, _P, _P, ctypes.c_int32]),
        "env_observe": (None, [_P] * 8),
        "env_boards": (None, [_P] * 6),
    }
    for name, (res, args) in sig.items():
        f = getattr(so, name)
        f.restype, f.argtypes = res, args
    info = np.zeros(7, dtype=np.int32)
    so.ck_info(info.ctypes.data)
    expect = (game.rows, game.cols, game.k, None, N_PLANES, ctypes.sizeof(BotParams), None)
    for i, (got, want) in enumerate(zip(info.tolist(), expect)):
        if want is not None and got != want:
            raise RuntimeError(f"engine.c and core.py disagree (field {i}: {got} != {want}); delete connectk/_build")
    so.threads = bool(info[6])
    return so


def _ptr(a):
    """The address of a numpy array's data, for C. The array must stay alive (be named) until the call returns."""
    if a is None:
        return None
    if not a.flags.c_contiguous:
        raise ValueError("C needs a contiguous array")
    return a.ctypes.data


# ---------------------------------------------------------------------------
# Board
# ---------------------------------------------------------------------------

class IllegalMove(Exception):
    pass


_DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))


class Board:
    """One position.

        board = Board("connect5")
        board.play(4)               # drop a stone for the side to move; returns its row
        board.grid                  # (rows, cols) int8: 0 empty, 1, 2; row 0 is the bottom
        board.heights               # (cols,) stones per column
        board.player                # side to move: 1 or 2
        board.winner                # 0 while playing, 1 or 2, or 3 for a draw (full board)
        board.moves                 # columns played so far
        board.legal_moves(), board.legal_mask(), board.done, board.copy(), board.render()
    """

    __slots__ = ("game", "grid", "heights", "player", "winner", "moves")

    def __init__(self, game="connect5", moves=()):
        self.game = get_game(game)
        self.grid = np.zeros((self.game.rows, self.game.cols), dtype=np.int8)
        self.heights = np.zeros(self.game.cols, dtype=np.int64)
        self.player = 1
        self.winner = 0
        self.moves = []
        for c in moves:
            self.play(c)

    @property
    def done(self):
        return self.winner != 0

    @property
    def last(self):
        """The last column played, or -1."""
        return self.moves[-1] if self.moves else -1

    def copy(self):
        b = Board.__new__(Board)
        b.game, b.grid, b.heights = self.game, self.grid.copy(), self.heights.copy()
        b.player, b.winner, b.moves = self.player, self.winner, list(self.moves)
        return b

    def legal_mask(self):
        if self.winner:
            return np.zeros(self.game.cols, dtype=bool)
        return self.heights < self.game.rows

    def legal_moves(self):
        return np.flatnonzero(self.legal_mask()).tolist()

    def is_legal(self, col):
        return (not self.winner and isinstance(col, (int, np.integer)) and 0 <= col < self.game.cols
                and self.heights[col] < self.game.rows)

    def play(self, col):
        """Drop a stone for the side to move. Returns the row it lands on."""
        if not self.is_legal(col):
            raise IllegalMove(f"column {col!r} is not legal here")
        col, me, g = int(col), self.player, self.game
        row = int(self.heights[col])
        self.grid[row, col] = me
        self.heights[col] = row + 1
        self.moves.append(col)
        self.player = 3 - me
        grid = self.grid
        for dr, dc in _DIRS:
            n = 1
            for s in (1, -1):
                r, c = row + s * dr, col + s * dc
                while 0 <= r < g.rows and 0 <= c < g.cols and grid[r, c] == me:
                    n += 1
                    r += s * dr
                    c += s * dc
            if n >= g.k:
                self.winner = me
                return row
        if len(self.moves) == g.cells:
            self.winner = 3
        return row

    def render(self, marks=".XO"):
        cols = range(self.game.cols)
        head = " ".join(str(c % 10) for c in cols)
        rows = [" ".join(marks[v] for v in self.grid[r]) for r in range(self.game.rows - 1, -1, -1)]
        return "\n".join([head, *rows, head])

    def __repr__(self):
        state = {0: f"player {self.player} to move", 3: "draw"}.get(self.winner, f"player {self.winner} won")
        return f"Board({self.game.name}, {len(self.moves)} moves, {state})\n{self.render()}"


def encode(boards, game=None) -> np.ndarray:
    """Network input for a list of Boards: (B, N_PLANES, rows, cols) uint8, from the view of each side to move.

    The planes are listed in PLANES. Training uses the same planes (VecEnv.obs),
    computed by the same C code. Convert with torch.from_numpy(x).float().
    """
    boards = list(boards)
    game = get_game(game or boards[0].game)
    cells = np.ascontiguousarray(np.stack([b.grid for b in boards]), dtype=np.int8)
    to_move = np.array([b.player for b in boards], dtype=np.int8)
    out = np.empty((len(boards), N_PLANES, game.rows, game.cols), dtype=np.uint8)
    lib(game).ck_encode(_ptr(cells), _ptr(to_move), len(boards), _ptr(out))
    return out


# ---------------------------------------------------------------------------
# Bots
# ---------------------------------------------------------------------------

def bot_params(game, **style) -> BotParams:
    """C parameters for a bot. Unset fields take the defaults below; see engine.c, section 4.

    attack[n]   value of a line with n of my stones and none of the opponent's
    defense[n]  value of spoiling a line with n opponent stones and none of mine
    """
    k = get_game(game).k
    attack = list(style.pop("attack", [0, 1, 4, 16, 64, 256, 1024, 4096][:k + 1]))
    defense = list(style.pop("defense", [0.8 * a for a in attack[:k]] + [0]))
    p = BotParams()
    p.attack[:] = (attack + [attack[-1]] * 8)[:8]
    p.defense[:] = (defense + [0.0] * 8)[:8]
    defaults = dict(center=2.0, stack=0.0, low=0.0, mirror=0.0, follow=0.0, p_win=1.0, p_block=1.0,
                    avoid_gift=1.0, lookahead=0.0, epsilon=0.0, temperature=0.0, noise=0.0,
                    defense_ratio=1.0, depth=0, max_nodes=0, vcf=0, playouts=0, uct=0.8)
    unknown = set(style) - set(defaults)
    if unknown:
        raise TypeError(f"unknown bot parameters: {sorted(unknown)}")
    for name, value in {**defaults, **style}.items():
        setattr(p, name, value)
    return p


def _styles(k):
    """The bot styles, as keyword arguments of bot_params, for lines of k."""
    a = [0, 1, 4, 16, 64, 256, 1024, 4096][:k + 1]
    steep = [0] + [8 ** i for i in range(k)]
    return {
        "random":    dict(epsilon=1.0),
        "sloppy":    dict(epsilon=0.3, p_block=0.5, temperature=1.0),
        "stacker":   dict(stack=3.0, low=0.5, center=0.0, p_block=0.9),
        "edge":      dict(center=-6.0, epsilon=0.05),
        "mirror":    dict(mirror=0.8, temperature=0.5),
        "rusher":    dict(attack=steep, defense=[0, 0, 0.5, 2, 10, 50, 200][:k] + [0], avoid_gift=0.0),
        "turtle":    dict(attack=[0.5 * x for x in a], defense=[3 * x for x in a[:k]] + [0], lookahead=0.3),
        "balanced":  dict(attack=a, defense=a[:k] + [0], temperature=0.3),
        "planner":   dict(attack=a, defense=[1.2 * x for x in a[:k]] + [0], lookahead=0.8),
        "search2":   dict(attack=a, depth=2, noise=1.0),
        "search4":   dict(attack=a, depth=4, noise=0.5, max_nodes=20000),
        # the two strongest: algorithms known to play this family of games well
        "threats":   dict(attack=a, depth=60, max_nodes=1000, vcf=10),    # alpha-beta + threat-space search
        "mcts":      dict(playouts=400, vcf=10),                          # Monte Carlo tree search
    }


# The bots you get. Part a: Connect 5 (these are also the bots Part a is graded on).
# Part b: Connect 6 training bots; Part b is graded on stronger held-out bots. No mcts in Part b: on the
# 13 x 13 board, 400 playouts play weakly (below stacker) and would make training twice as slow.
BOTS = {
    "connect5": _styles(5),
    "connect6": {name: style for name, style in _styles(6).items() if name != "mcts"},
    "connect4": {"random": dict(epsilon=1.0), "search2": dict(depth=2)},
}


class Bot:
    """A rule-based player: Bot("hard", "connect5", depth=4). choose(board) -> column."""

    def __init__(self, name, game, seed=0, **style):
        self.name, self.game, self.seed, self.style = name, get_game(game), seed, dict(style)
        self.params = bot_params(self.game, **style)
        self.rng = np.array([(seed * 0x9E3779B97F4A7C15 + 1) % 2**64], dtype=np.uint64)

    def choose(self, board):
        cells = np.ascontiguousarray(board.grid, dtype=np.int8)
        col = lib(self.game).ck_bot_move(_ptr(cells), board.player, board.last, ctypes.byref(self.params),
                                         _ptr(self.rng))
        if col < 0:
            raise ValueError("the game is over")
        return int(col)

    def __reduce__(self):                       # picklable (a fresh random stream), for worker processes
        return (_make_bot, (self.name, self.game.name, self.seed, self.style))

    def __repr__(self):
        return f"Bot({self.name!r}, {self.game.name})"


def _make_bot(name, game, seed, style):
    return Bot(name, game, seed, **style)


def make_bots(game, names=None, seed=0, roster=None):
    """{name: Bot} for a game's roster (BOTS[game] unless given), all or the given names."""
    game = get_game(game)
    roster = BOTS[game.name] if roster is None else roster
    names = list(roster) if names is None else list(names)
    return {n: Bot(n, game, seed=seed * 1000 + i, **roster[n]) for i, n in enumerate(names)}


# ---------------------------------------------------------------------------
# Many games at once
# ---------------------------------------------------------------------------

def default_threads():
    """CPU cores to step the games on (all but one, at most 16)."""
    return max(1, min(16, (os.cpu_count() or 2) - 1))


class VecEnv:
    """n games of a learner against opponents, played in C.

        env = VecEnv("connect5", 256, bots={"random": {...}, ...}, weights={"random": 1.0})
        env.reset()
        env.obs        (n, N_PLANES, rows, cols) uint8   the learner's input in every game
        env.mask       (n, cols) bool                    the learner's legal columns
        env.step(actions)                                one learner move per game, then the opponents reply
        env.reward     (n,) float32   +1 / 0 / -1 for a game that ended in the last step, else 0
        env.ended      (n,) bool      a game ended in the last step (with autoreset, a new one has begun)
        env.ended_opp  (n,) int16     the opponent kind of the game that ended (an index into env.kinds)

    Opponent kinds: the C bots in `bots` ({name: style}), then `external`
    names: players that run in Python (for example frozen copies of your
    network). When an external player is to move, step() calls
    external_policy(kinds, obs, mask) -> columns for those games.

    With autoreset (the default), a finished game restarts at once with an
    opponent kind drawn from `weights`, a random color for the learner, and
    `opening_plies` random moves in the middle half of the board. Without it,
    finished games stay over (env.done) until reset_game().

    Each game has its own random stream: for a seed, the games are the same
    for every number of threads.
    """

    def __init__(self, game, n, bots=None, weights=None, external=(), opening_plies=2, autoreset=True,
                 threads=None, seed=0):
        self.game = get_game(game)
        self.n = int(n)
        self.lib = lib(self.game)
        g = self.game
        self.bots = dict(bots if bots is not None else BOTS[g.name])
        self.kinds = list(self.bots) + list(external)
        self.n_bots = len(self.bots)
        if len(set(self.kinds)) != len(self.kinds):
            raise ValueError("opponent names must be distinct")
        self._params = (BotParams * max(1, self.n_bots))(*[bot_params(g, **s) for s in self.bots.values()])
        threads = default_threads() if threads is None else threads
        self._h = self.lib.env_new(self.n, seed % 2**64, max(1, min(threads, self.n)))
        self.obs = np.zeros((self.n, N_PLANES, g.rows, g.cols), dtype=np.uint8)
        self.mask = np.zeros((self.n, g.cols), dtype=bool)
        self.reward = np.zeros(self.n, dtype=np.float32)
        self.ended = np.zeros(self.n, dtype=bool)
        self.ended_opp = np.full(self.n, -1, dtype=np.int16)
        self.ended_len = np.zeros(self.n, dtype=np.int16)
        self.done = np.zeros(self.n, dtype=bool)
        self._actions = np.zeros(self.n, dtype=np.int32)
        self._widx = np.zeros(self.n, dtype=np.int32)
        self._wkind = np.zeros(self.n, dtype=np.int16)
        self._wobs = np.zeros_like(self.obs)
        self._wmask = np.zeros_like(self.mask)
        self.set_weights(weights or {name: 1.0 for name in self.bots})
        self.set_options(opening_plies, autoreset)

    def __del__(self):
        h, self._h = getattr(self, "_h", None), None
        if h:
            self.lib.env_free(h)

    def close(self):
        self.__del__()

    def set_weights(self, weights):
        """How often each opponent kind is drawn for a new game: {name: weight} (missing names get 0)."""
        unknown = set(weights) - set(self.kinds)
        if unknown:
            raise KeyError(f"unknown opponents {sorted(unknown)}; the kinds are {self.kinds}")
        w = np.array([max(0.0, float(weights.get(k, 0.0))) for k in self.kinds], dtype=np.float64)
        if w.sum() <= 0:
            raise ValueError("the opponent weights must not all be zero")
        self.weights = dict(zip(self.kinds, (w / w.sum()).tolist()))
        self.lib.env_set_opponents(self._h, ctypes.cast(self._params, _P), self.n_bots, _ptr(w), len(self.kinds))

    def set_options(self, opening_plies=2, autoreset=True):
        self.opening_plies, self.autoreset = int(opening_plies), bool(autoreset)
        self.lib.env_set_options(self._h, self.opening_plies, int(self.autoreset))

    def reset(self, external_policy=None):
        """A new random game in every slot."""
        self.lib.env_reset_all(self._h)
        self._finish(external_policy)

    def reset_game(self, i, opening, side, opponent):
        """Slot i: a given game. side: the learner's color (1 or 2); opponent: a kind name or index.

        Call observe() (or step()) afterwards to refresh env.obs.
        """
        kind = self.kinds.index(opponent) if isinstance(opponent, str) else int(opponent)
        op = np.asarray(list(opening), dtype=np.int32)
        self.lib.env_reset_game(self._h, int(i), _ptr(op), len(op), int(side), kind)

    def step(self, actions, external_policy=None):
        """The learner's column in every game where it is to move (other entries are ignored)."""
        self._actions[:] = actions
        self.lib.env_step(self._h, _ptr(self._actions))
        self._finish(external_policy)

    def observe(self, external_policy=None):
        self._finish(external_policy)

    def _finish(self, external_policy):
        while True:
            m = self.lib.env_waiting(self._h, _ptr(self._widx), _ptr(self._wkind), _ptr(self._wobs),
                                     _ptr(self._wmask))
            if m == 0:
                break
            if external_policy is None:
                raise RuntimeError("games wait for an external player, but no external_policy was given")
            cols = np.asarray(external_policy(self._wkind[:m], self._wobs[:m], self._wmask[:m]), dtype=np.int32)
            self.lib.env_step_external(self._h, _ptr(self._widx), _ptr(cols), m)
        self.lib.env_observe(self._h, _ptr(self.obs), _ptr(self.mask), _ptr(self.reward), _ptr(self.ended),
                             _ptr(self.ended_opp), _ptr(self.ended_len), _ptr(self.done))

    def boards(self):
        """The current positions, as arrays: cells (n, rows, cols), to_move, learner side, opponent kind, winner."""
        g = self.game
        cells = np.zeros((self.n, g.rows, g.cols), dtype=np.int8)
        to_move, side, winner = (np.zeros(self.n, dtype=np.int8) for _ in range(3))
        opp = np.zeros(self.n, dtype=np.int16)
        self.lib.env_boards(self._h, _ptr(cells), _ptr(to_move), _ptr(side), _ptr(opp), _ptr(winner))
        return cells, to_move, side, opp, winner
