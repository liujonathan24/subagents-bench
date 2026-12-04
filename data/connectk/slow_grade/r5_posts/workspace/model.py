"""The network: an MLP on the board planes 0-4 and the "I moved first" bit.

make_net(**net) must return a torch module with net(x) -> (policy logits [batch, 9], value [batch]),
where x is connectk.train.to_input(obs) ([batch, planes, 9, 9]). At most 250,000 parameters.

The greedy pick is the move of a fast alpha-beta search (compiled C, with a pure-Python
fallback) over the position decoded from the input planes; the MLP's policy breaks ties.
"""

import hashlib
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

import torch
from torch import nn

R = C = 9
K = 5
WIN = 1_000_000

ENGINE_C = r"""
#define _POSIX_C_SOURCE 199309L
#include <stdint.h>
#include <string.h>
#include <time.h>
typedef unsigned __int128 u128;
#define R 9
#define C 9
#define K 5
#define NC 81
#define MAXW 140
#define MAXCW 24
static u128 WM[MAXW]; static int NW;
static u128 CW[NC][MAXCW]; static int NCW[NC]; static int CWI[NC][MAXCW];
static const int SCORE[6] = {0,1,14,180,4000,0};
static const int VAL[6][3] = {{0,0,0},{1,2,3},{20,35,50},{300,700,1500},{5000,25000,80000},{100000,100000,100000}};
static int EXT[MAXW][2];
static inline int pc(u128 x){ return __builtin_popcountll((unsigned long long)x) + __builtin_popcountll((unsigned long long)(x>>64)); }
static inline int gv(int a,int b){ if(a){ if(b) return 0; return SCORE[a]; } if(b){ return -(SCORE[b] + (SCORE[b]>>2)); } return 0; }
static inline int gv2(int a,int b,int open){ if(a){ if(b) return 0; return VAL[a][open]; } if(b){ return -(VAL[b][open]*6/5); } return 0; }
static inline int nopen(int i, u128 occ){ int e0=EXT[i][0], e1=EXT[i][1]; int o=0;
  if(e0>=0 && !((occ>>e0)&1)) o++; if(e1>=0 && !((occ>>e1)&1)) o++; return o; }
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec + 1e-9*t.tv_nsec; }
static double g_deadline; static long g_nodes; static int g_stop;

static void build(void){
  NW=0; for(int i=0;i<NC;i++) NCW[i]=0;
  for(int r=0;r<R;r++) for(int c=0;c<C;c++){
    int dirs[4][2]={{0,1},{1,0},{1,1},{1,-1}};
    for(int d=0;d<4;d++){
      int dr=dirs[d][0], dc=dirs[d][1];
      int r2=r+dr*(K-1), c2=c+dc*(K-1);
      if(r2<0||r2>=R||c2<0||c2>=C) continue;
      u128 m=0; int cells[K];
      for(int i=0;i<K;i++){ int rr=r+dr*i, cc=c+dc*i; m |= ((u128)1)<<(rr*C+cc); cells[i]=rr*C+cc; }
      WM[NW]=m;
      int e0r=r-dr, e0c=c-dc, e1r=r2+dr, e1c=c2+dc;
      EXT[NW][0] = (e0r>=0&&e0r<R&&e0c>=0&&e0c<C) ? e0r*C+e0c : -1;
      EXT[NW][1] = (e1r>=0&&e1r<R&&e1c>=0&&e1c<C) ? e1r*C+e1c : -1;
      for(int i=0;i<K;i++){ int x=cells[i]; CWI[x][NCW[x]]=NW; CW[x][NCW[x]++] = m; }
      NW++;
    }
  }
}

static long static_score(u128 mine, u128 theirs){
  long s=0; u128 occ=mine|theirs;
  for(int i=0;i<NW;i++){ u128 w=WM[i]; s += gv2(pc(w&mine), pc(w&theirs), nopen(i,occ)); }
  return s;
}

/* score of playing at cell for `mine` side, given current mine/theirs */
static long delta(u128 mine, u128 theirs, int cell){
  long d=0; u128 occ=mine|theirs; int idx;
  for(int i=0;i<NCW[cell];i++){ u128 w=CW[cell][i]; int a=pc(w&mine), b=pc(w&theirs);
    idx = CWI[cell][i]; int o = nopen(idx, occ); d += gv2(a+1,b,o)-gv2(a,b,o); }
  return d;
}

static int wins_at(u128 mine, int cell){
  for(int i=0;i<NCW[cell];i++){ u128 w=CW[cell][i]; if((w&mine)==w) return 1; }
  return 0;
}

static int negamax(u128 mine, u128 theirs, int *h, int depth, int alpha, int beta, long score, int ply){
  if((++g_nodes & 1023)==0 && now()>g_deadline){ g_stop=1; return 0; }
  int legal[C], nl=0;
  for(int c=0;c<C;c++) if(h[c]<R) legal[nl++]=c;
  if(nl==0) return 0;
  /* immediate win */
  for(int i=0;i<nl;i++){ int c=legal[i]; int cell=h[c]*C+c; u128 b=((u128)1)<<cell; if(wins_at(mine|b,cell)) return 1000000-ply; }
  /* forced blocks */
  int forced[C], nf=0;
  for(int i=0;i<nl;i++){ int c=legal[i]; int cell=h[c]*C+c; u128 b=((u128)1)<<cell; if(wins_at(theirs|b,cell)) forced[nf++]=c; }
  if(nf){ for(int i=0;i<nf;i++) legal[i]=forced[i]; nl=nf; }
  if(depth<=0){ if(nf) return -(1000000-ply-1); return (int)score; }
  /* order */
  int gain[C];
  if(!nf){
    for(int i=0;i<nl;i++){ int c=legal[i]; int cell=h[c]*C+c; u128 b=((u128)1)<<cell;
      long dm = delta(mine,theirs,cell), dopp = delta(theirs,mine,cell);
      gain[i] = (int)(dm*2 + dopp); gain[i] += 8 - 2*(c>4?c-4:4-c); }
    for(int i=1;i<nl;i++){ int k=legal[i], gk=gain[i], j=i-1; while(j>=0 && gain[j]<gk){ legal[j+1]=legal[j]; gain[j+1]=gain[j]; j--; } legal[j+1]=k; gain[j+1]=gk; }
  }
  int best = -2000000;
  for(int i=0;i<nl;i++){
    int c=legal[i]; int cell=h[c]*C+c; u128 b=((u128)1)<<cell;
    long d = delta(mine,theirs,cell);
    h[c]++;
    int v = -negamax(theirs, mine|b, h, depth-1, -beta, -alpha, -(score+d), ply+1);
    h[c]--;
    if(g_stop) return 0;
    if(v>best){ best=v; if(v>alpha){ alpha=v; if(alpha>=beta) break; } }
  }
  return best;
}

/* root: returns best column, fills scores; iterative deepening under a time budget */
static int g_built=0;
int best_move(const int *cells, int to_move, double budget, int *out_scores){
  if(!g_built){ build(); g_built=1; }
  int h[C]; u128 mine=0, theirs=0;
  for(int c=0;c<C;c++) h[c]=0;
  for(int i=0;i<NC;i++){ int v=cells[i]; if(!v) continue; int r=i/C, c=i%C; u128 b=((u128)1)<<i;
    if(v==to_move) mine|=b; else theirs|=b; if(r+1>h[c]) h[c]=r+1; }
  int legal[C], nl=0; for(int c=0;c<C;c++) if(h[c]<R) legal[nl++]=c;
  for(int c=0;c<C;c++) out_scores[c]=-2000000;
  if(nl==0) return -1;
  /* immediate win at the root */
  for(int i=0;i<nl;i++){ int c=legal[i]; int cell=h[c]*C+c; u128 b=((u128)1)<<cell;
    if(wins_at(mine|b,cell)) return c; }
  long score = static_score(mine,theirs);
  g_deadline = now()+budget; g_nodes=0; g_stop=0;
  int best = legal[0];
  int order[C]; for(int i=0;i<nl;i++) order[i]=legal[i];
  for(int depth=2; depth<=12; depth++){
    int cur[C]; int alpha=-2000000; int localbest=order[0]; int done=1;
    for(int i=0;i<nl;i++){
      int c=order[i]; int cell=h[c]*C+c; u128 b=((u128)1)<<cell;
      long d = delta(mine,theirs,cell);
      h[c]++;
      int v = -negamax(theirs, mine|b, h, depth-1, -2000000, -alpha, -(score+d), 1);
      h[c]--;
      if(g_stop){ done=0; break; }
      cur[c]=v; out_scores[c]=v;
      if(v>alpha){ alpha=v; localbest=c; }
    }
    if(!done) break;
    best = localbest;
    /* reorder by score */
    for(int i=1;i<nl;i++){ int k=order[i], j=i-1; while(j>=0 && out_scores[order[j]]<out_scores[k]){ order[j+1]=order[j]; j--; } order[j+1]=k; }
    if(alpha>=999000 || now()>g_deadline) break;
  }
  return best;
}
"""


def _build_py():
    windows, cellwin = [], [[] for _ in range(R * C)]
    for r in range(R):
        for c in range(C):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                r2, c2 = r + dr * (K - 1), c + dc * (K - 1)
                if 0 <= r2 < R and 0 <= c2 < C:
                    m, cells = 0, []
                    for i in range(K):
                        rr, cc = r + dr * i, c + dc * i
                        m |= 1 << (rr * C + cc)
                        cells.append(rr * C + cc)
                    windows.append(m)
                    for x in cells:
                        cellwin[x].append(m)
    return tuple(windows), tuple(tuple(w) for w in cellwin)


WINDOWS, CELLWIN = _build_py()
SCORE = (0, 1, 14, 180, 4000, 0)
CELLBIT = tuple(1 << i for i in range(R * C))


def _wins(cell, mine):
    for m in CELLWIN[cell]:
        if m & mine == m:
            return True
    return False


def _evaluate(mine, theirs):
    s = 0
    for m in WINDOWS:
        a = (m & mine).bit_count()
        if a:
            if m & theirs:
                continue
            s += SCORE[a]
        else:
            b = (m & theirs).bit_count()
            if b:
                s -= SCORE[b] + (SCORE[b] >> 2)
    return s


def _order(mine, theirs, heights, legal):
    out = []
    for c in legal:
        cell = heights[c] * C + c
        b = CELLBIT[cell]
        nm, nt = mine | b, theirs | b
        gain = 0
        for m in CELLWIN[cell]:
            a = (m & nm).bit_count()
            if a:
                gain += SCORE[a] * 4 if a >= 4 else SCORE[a]
            bq = (m & nt).bit_count()
            if bq:
                gain += SCORE[bq] * 3 if bq >= 4 else SCORE[bq]
        gain += 6 - abs(c - 4)
        out.append((gain, c))
    out.sort(reverse=True)
    return [c for _, c in out]


def _search(mine, theirs, heights, depth, alpha, beta, deadline, ply):
    legal = [c for c in range(C) if heights[c] < R]
    if not legal:
        return 0
    for c in legal:
        cell = heights[c] * C + c
        if _wins(cell, mine | CELLBIT[cell]):
            return WIN - ply
    forced = [c for c in legal if _wins(heights[c] * C + c, theirs | CELLBIT[heights[c] * C + c])]
    if forced:
        legal = forced
    if depth <= 0:
        if forced:
            return -(WIN - ply - 1)
        return _evaluate(mine, theirs)
    if time.perf_counter() > deadline:
        return _evaluate(mine, theirs)
    if not forced:
        legal = _order(mine, theirs, heights, legal)
    best = -WIN * 2
    for c in legal:
        cell = heights[c] * C + c
        b = CELLBIT[cell]
        heights[c] += 1
        v = -_search(theirs, mine | b, heights, depth - 1, -beta, -alpha, deadline, ply + 1)
        heights[c] -= 1
        if v > best:
            best = v
            if v > alpha:
                alpha = v
                if alpha >= beta:
                    break
    return best


def _best_move_py(mine, theirs, heights, budget):
    legal = [c for c in range(C) if heights[c] < R]
    if not legal:
        return None
    deadline = time.perf_counter() + budget
    order = _order(mine, theirs, heights, legal)
    depth = 2
    while depth <= 8:
        scores = {}
        alpha = -WIN * 2
        for c in order:
            cell = heights[c] * C + c
            b = CELLBIT[cell]
            heights[c] += 1
            v = -_search(theirs, mine | b, heights, depth - 1, -WIN * 2, -alpha, deadline, 1)
            heights[c] -= 1
            scores[c] = v
            if v > alpha:
                alpha = v
        order = sorted(legal, key=lambda c: -scores[c])
        if alpha >= WIN - 20 or time.perf_counter() > deadline:
            break
        depth += 1
    return order[0]


def _compile():
    """Compile the C engine once, into a cache folder; return the loaded library or None."""
    src = ENGINE_C.encode()
    tag = hashlib.sha1(src).hexdigest()[:12]
    for d in (pathlib.Path(tempfile.gettempdir()) / "ck5search",
              pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache")) / "ck5search"):
        try:
            d.mkdir(parents=True, exist_ok=True)
            probe = d / f".p{os.getpid()}"
            probe.write_text("")
            probe.unlink()
            break
        except OSError:
            d = None
    if d is None:
        return None
    out = d / f"eng_{tag}.so"
    if not out.exists():
        cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if cc is None:
            return None
        cfile = d / f"eng_{tag}.c"
        cfile.write_bytes(src)
        tmp = d / f"eng_{tag}.{os.getpid()}.tmp"
        for arch in (["-march=native"], []):
            cmd = [cc, "-O3", "-std=c11", "-shared", "-fPIC", *arch, str(cfile), "-o", str(tmp), "-lm"]
            if subprocess.run(cmd, capture_output=True, text=True).returncode == 0:
                os.replace(tmp, out)
                break
        else:
            return None
    try:
        import ctypes
        lib = ctypes.CDLL(str(out))
        lib.best_move.restype = ctypes.c_int
        lib.best_move.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_double,
                                  ctypes.POINTER(ctypes.c_int)]
        return lib
    except OSError:
        return None


_LIB = None
_TRIED = False


def _lib():
    global _LIB, _TRIED
    if not _TRIED:
        _TRIED = True
        _LIB = _compile()
    return _LIB


def _decode(x):
    """Board planes -> (mine, theirs, heights) for one position."""
    mine = theirs = 0
    heights = [0] * C
    for r in range(R):
        for c in range(C):
            if x[0, r, c]:
                mine |= CELLBIT[r * C + c]
            elif x[1, r, c]:
                theirs |= CELLBIT[r * C + c]
    for c in range(C):
        h = 0
        for r in range(R):
            if x[0, r, c] or x[1, r, c]:
                h = r + 1
        heights[c] = h
    return mine, theirs, heights


def make_net(hidden=192, layers=3, rows=9, cols=9, budget=0.5):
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
            self.budget = budget

        def forward(self, x):
            with torch.inference_mode():
                h = self.body(torch.cat([x[:, :5].flatten(1), x[:, 6, 0, :1]], dim=1))
                pol = self.policy(h)
                val = self.value(h).squeeze(1)
            b = x.shape[0]
            if not self.budget:
                return pol, val
            lib = _lib()
            share = getattr(self, 'per_board', 0.0) or min(self.budget, max(0.02, 1.5 / b))
            out = pol.clone()
            xs = x.detach().cpu().numpy()
            if lib is not None:
                import ctypes
                import numpy as np
                cells = np.zeros(R * C, dtype=np.int32)
                scores = np.zeros(C, dtype=np.int32)
                pcells = cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
                pscores = scores.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
                for i in range(b):
                    xi = xs[i]
                    cells[:] = 0
                    to_move = 1 if xi[6, 0, 0] > 0 else 2
                    cells[(xi[0] > 0).ravel()] = to_move
                    cells[(xi[1] > 0).ravel()] = 3 - to_move
                    mv = lib.best_move(pcells, to_move, share, pscores)
                    if mv >= 0:
                        out[i] = out[i] * 0.01
                        out[i, mv] += 1e4
            else:
                for i in range(b):
                    mine, theirs, heights = _decode(xs[i])
                    mv = _best_move_py(mine, theirs, heights, share)
                    if mv is not None:
                        out[i] = out[i] * 0.01
                        out[i, mv] += 1e4
            return out, val

    return Net()
