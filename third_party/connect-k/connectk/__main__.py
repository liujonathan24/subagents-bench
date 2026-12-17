"""Command line.

    python3 -m connectk play --game connect5 --vs planner        # you against a bot, in the terminal
    python3 -m connectk play --game connect6 --vs submission_b   # you against a submission folder
    python3 -m connectk match submission_a planner --game connect5 --openings 20
    python3 -m connectk bots --game connect5 --openings 4         # round robin of the bots
    python3 -m connectk check submission_a --game connect5        # check a submission like the grader
    python3 -m connectk build                                     # compile the C engine for both games

A player is a bot name (see `bots`), "random", or a submission folder.
"""

import argparse
import pathlib
import sys

from .core import BOTS, GAMES, Board, lib, make_bots
from .play import RandomPlayer, Submission, check, make_openings, play_match, round_robin


def make_player(game, ref, seed=0):
    if ref == "random":
        return RandomPlayer(seed=seed)
    if ref in BOTS[game]:
        return make_bots(game, [ref], seed=seed)[ref]
    if (pathlib.Path(ref) / "agent.py").exists():
        return Submission(ref)
    sys.exit(f"unknown player {ref!r}: give a bot name ({', '.join(BOTS[game])}), 'random', or a submission folder")


class Human:
    name = "you"

    def choose(self, board):
        print(board.render())
        while True:
            s = input(f"your move (column 0-{board.game.cols - 1}, q to quit): ").strip()
            if s == "q":
                sys.exit(0)
            if s.isdigit() and board.is_legal(int(s)):
                return int(s)
            print("not a legal column")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m connectk", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play", help="play against a bot or a submission in the terminal")
    p.add_argument("--game", default="connect5", choices=["connect5", "connect6"])
    p.add_argument("--vs", default="planner")
    p.add_argument("--second", action="store_true", help="move second")
    p = sub.add_parser("match", help="two players play every opening twice")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--game", default="connect5", choices=["connect5", "connect6"])
    p.add_argument("--openings", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("bots", help="round robin of the bots of a game")
    p.add_argument("--game", default="connect5", choices=["connect5", "connect6"])
    p.add_argument("--openings", type=int, default=4)
    p = sub.add_parser("check", help="check a submission folder like the grader")
    p.add_argument("folder")
    p.add_argument("--game", required=True, choices=["connect5", "connect6"])
    sub.add_parser("build", help="compile the C engine for both games")
    args = ap.parse_args(argv)

    if args.cmd == "play":
        other = make_player(args.game, args.vs)
        board = Board(args.game)
        players = {1: other, 2: Human()} if args.second else {1: Human(), 2: other}
        while not board.done:
            board.play(players[board.player].choose(board.copy()))
        print(board.render())
        print({3: "draw"}.get(board.winner, f"{'X' if board.winner == 1 else 'O'} wins"))
    elif args.cmd == "match":
        a, b = make_player(args.game, args.a), make_player(args.game, args.b, seed=1)
        print(play_match(a, b, args.game, make_openings(args.game, args.openings, seed=args.seed)))
    elif args.cmd == "bots":
        print(round_robin(make_bots(args.game), args.game, make_openings(args.game, args.openings),
                          anchor=("random", 0.0)))
    elif args.cmd == "check":
        report = check(args.folder, args.game)
        sys.exit(0 if report["ok"] else 1)
    elif args.cmd == "build":
        for name in ("connect5", "connect6"):
            lib(GAMES[name])
            print(f"built the engine for {name}")


if __name__ == "__main__":
    main()
