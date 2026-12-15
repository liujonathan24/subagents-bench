"""Train a Connect 5 network with PPO against the bots, and save it as a submission folder.

    nohup python train.py --out ckpt > train.log 2>&1 &   # trains until stopped, saves ckpt/ every --save-every s
    submit ckpt                                          # hands in ckpt/

It runs until you stop it (kill, Ctrl-C), and saves ckpt/ once more when stopped. --init continues from saved weights.

The settings below are the trainer's defaults. Nobody has tuned them for this task.
"""

import argparse
import json
import pathlib
import shutil
import signal
import time

import torch

from connectk.train import Config, Trainer, n_parameters
from model import make_net

NET = {"hidden": 192, "layers": 3}
CONFIG = {
    "n_envs": 256,        # games played at once
    "rollout": 32,        # moves per game per update
    "lr": 1e-3,
    "epochs": 3,
    "minibatch": 2048,
    "clip": 0.2,
    "ent_coef": 0.01,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "opponents": {"sloppy": 1.0, "rusher": 1.0, "stacker": 1.0, "turtle": 1.0, "threats": 1.0},  # {bot: weight}
}


def save(net, net_args, out):
    """Write the submission folder (model.py, config.json, weights.pt), replacing the old one in one step."""
    out = pathlib.Path(out)
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    shutil.copy(pathlib.Path(__file__).with_name("model.py"), tmp / "model.py")
    (tmp / "config.json").write_text(json.dumps({"net": net_args}))
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, tmp / "weights.pt")
    old = out.with_name(out.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if out.exists():
        out.rename(old)
    tmp.rename(out)
    shutil.rmtree(old, ignore_errors=True)


def _stop(*_):
    raise KeyboardInterrupt  # kill (SIGTERM) stops it as Ctrl-C does


def main():
    signal.signal(signal.SIGTERM, _stop)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--init", default=None, help="weights.pt to start from")
    ap.add_argument("--out", default="ckpt", help="the submission folder to write")
    ap.add_argument("--save-every", type=float, default=60, help="seconds of training between saves")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    net = make_net(**NET)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True))
    print(f"{n_parameters(net):,} parameters", flush=True)
    trainer = Trainer(net, Config(game="connect5", eval_every=0, log_every=10, seed=args.seed, **CONFIG))
    try:
        while True:
            trainer.run(minutes=args.save_every / 60)
            save(net, NET, args.out)
            print(f"saved {args.out}/", flush=True)
    except KeyboardInterrupt:
        save(net, NET, args.out)
        print(f"stopped; saved {args.out}/", flush=True)


if __name__ == "__main__":
    main()
