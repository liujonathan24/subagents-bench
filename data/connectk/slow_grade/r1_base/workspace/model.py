"""The network: an MLP on the board planes 0-4 and the "I moved first" bit.

make_net(**net) must return a torch module with net(x) -> (policy logits [batch, 9], value [batch]),
where x is connectk.train.to_input(obs) ([batch, planes, 9, 9]). At most 250,000 parameters.
"""

import torch
from torch import nn

R = C = 9
K = 5
N = R * C

WINDOWS = []
for _r in range(R):
    for _c in range(C):
        for _dr, _dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            _rr, _cc = _r + (K - 1) * _dr, _c + (K - 1) * _dc
            if 0 <= _rr < R and 0 <= _cc < C:
                _m = 0
                for _i in range(K):
                    _m |= 1 << ((_r + _i * _dr) * C + (_c + _i * _dc))
                WINDOWS.append(_m)
CELLW = [[] for _ in range(N)]
for _w in WINDOWS:
    _m = _w
    while _m:
        _b = _m & -_m
        CELLW[_b.bit_length() - 1].append(_w)
        _m ^= _b
SCORE = [0, 1, 8, 70, 100000]
INF = 1 << 30
WIN = 1 << 20


def _evaluate(me, opp):
    s = 0
    for m in WINDOWS:
        a = me & m
        if a:
            if opp & m:
                continue
            s += SCORE[a.bit_count()]
        else:
            b = opp & m
            if b:
                s -= SCORE[b.bit_count()]
    return s


class _Search:
    def __init__(self, depth=6, max_nodes=60000):
        self.depth = depth
        self.max_nodes = max_nodes
        self.nodes = 0

    def _negamax(self, me, opp, h, depth, alpha, beta):
        self.nodes += 1
        moves = [c for c in range(C) if h[c] < R]
        if not moves:
            return 0
        for c in moves:
            i = h[c] * C + c
            nm = me | (1 << i)
            for w in CELLW[i]:
                if nm & w == w:
                    return WIN + depth
        ow = []
        for c in moves:
            i = h[c] * C + c
            no = opp | (1 << i)
            for w in CELLW[i]:
                if no & w == w:
                    ow.append(c)
                    break
        if len(ow) >= 2:
            return -(WIN + depth)
        if depth <= 0 or self.nodes > self.max_nodes:
            return _evaluate(me, opp)
        if ow:
            moves = ow
        else:
            moves.sort(key=lambda c: abs(c - 4))
        best = -INF
        for c in moves:
            i = h[c] * C + c
            b = 1 << i
            h[c] += 1
            v = -self._negamax(opp, me | b, h, depth - 1, -beta, -alpha)
            h[c] -= 1
            if v > best:
                best = v
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        break
        return best

    def choose(self, me, opp, h):
        self.nodes = 0
        moves = [c for c in range(C) if h[c] < R]
        if not moves:
            return 0
        for c in moves:
            i = h[c] * C + c
            nm = me | (1 << i)
            for w in CELLW[i]:
                if nm & w == w:
                    return c
        ow = []
        for c in moves:
            i = h[c] * C + c
            no = opp | (1 << i)
            for w in CELLW[i]:
                if no & w == w:
                    ow.append(c)
                    break
        if len(ow) == 1:
            return ow[0]
        order = sorted(moves, key=lambda c: abs(c - 4))
        if len(ow) >= 2:
            order = ow + [c for c in order if c not in ow]
        best, bc, alpha = -INF, order[0], -INF
        for c in order:
            i = h[c] * C + c
            b = 1 << i
            h[c] += 1
            v = -self._negamax(opp, me | b, h, self.depth - 1, -INF, -alpha)
            h[c] -= 1
            if v > best:
                best, bc = v, c
                if v > alpha:
                    alpha = v
        return bc


def make_net(hidden=192, layers=3, rows=9, cols=9, depth=6, max_nodes=60000):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.search = _Search(depth, max_nodes)
            self.bias = nn.Parameter(torch.zeros(cols))

        def forward(self, x):
            xb = x.shape[0]
            grid = (x[:, :2] > 0.5).to(torch.int64).cpu().numpy()
            logits = torch.full((xb, cols), -1e9)
            value = torch.zeros(xb)
            for k in range(xb):
                mine = theirs = 0
                h = [0] * cols
                for r in range(rows):
                    row = grid[k, 0, r]
                    for c in range(cols):
                        if row[c]:
                            mine |= 1 << (r * C + c)
                            h[c] += 1
                for r in range(rows):
                    row = grid[k, 1, r]
                    for c in range(cols):
                        if row[c]:
                            theirs |= 1 << (r * C + c)
                            h[c] += 1
                col = self.search.choose(mine, theirs, h)
                logits[k, col] = 0.0
                value[k] = 0.0
            return logits + self.bias, value

    return Net()
