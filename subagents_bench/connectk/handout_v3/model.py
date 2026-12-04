"""The network: an MLP on the board planes 0-4 and the "I moved first" bit.

make_net(**net) returns a torch module with net(x) -> (policy logits [batch, 9], value [batch]), where x is
connectk.core.encode(boards) as a float tensor ([batch, planes, 9, 9]). The grader uses this file as it is, with the
make_net arguments in config.json ("hidden" and "layers") and your weights.pt: a change to this file has no effect
on the score. At most 250,000 parameters (hidden 192 and 3 layers: 154,000).
"""

import torch
from torch import nn


def make_net(hidden=192, layers=3, rows=9, cols=9):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            body, width = [], 5 * rows * cols + 1
            for _ in range(layers):
                body += [nn.Linear(width, hidden), nn.ReLU()]
                width = hidden
            self.body = nn.Sequential(*body)
            self.policy = nn.Linear(hidden, cols)
            self.value = nn.Sequential(nn.Linear(hidden, 1), nn.Tanh())

        def forward(self, x):
            h = self.body(torch.cat([x[:, :5].flatten(1), x[:, 6, 0, :1]], dim=1))
            return self.policy(h), self.value(h).squeeze(1)

    return Net()
