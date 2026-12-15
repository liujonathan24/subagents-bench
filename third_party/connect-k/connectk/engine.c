/*
 * connectk engine: Connect-k with gravity, its bots, and a batched training
 * environment. Python loads it through ctypes (see core.py).
 *
 * The board size is fixed at compile time, so every loop has constant bounds:
 *
 *     cc -O3 -shared -fPIC -DROWS=9  -DCOLS=9  -DK=5 engine.c -o engine_c5.so   (Connect 5)
 *     cc -O3 -shared -fPIC -DROWS=13 -DCOLS=13 -DK=6 engine.c -o engine_c6.so   (Connect 6)
 *
 * core.py does this for you on first import and caches the result.
 *
 * Contents
 *   1. Tables     every line of K cells ("window"), and the windows through each cell
 *   2. Position   cells, column heights, and per-window stone counts, updated per move
 *   3. Features   the network input planes
 *   4. Bots       one parameterized bot: heuristic play, alpha-beta search,
 *                 threat-space search, Monte Carlo tree search
 *   5. Env        many games at once, played by a thread pool
 *   6. Exports    the functions core.py calls
 *
 * Board layout: cell index = row * COLS + col, row 0 is the bottom row.
 * Players are 1 (moves first) and 2. A window is K cells in a line (across,
 * up, or along a diagonal); a player wins by filling one.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef _WIN32
#include <pthread.h>
#define HAVE_THREADS 1
#else
#define HAVE_THREADS 0
#endif

#if !defined(ROWS) || !defined(COLS) || !defined(K)
#error "compile with -DROWS=<rows> -DCOLS=<cols> -DK=<line length>"
#endif
#if K > 7 || K < 3 || K > ROWS || K > COLS || ROWS > 16 || COLS > 16
#error "supported: 3 <= K <= 7, K <= ROWS <= 16, K <= COLS <= 16"
#endif

#define NCELL (ROWS * COLS)
#define NWIN (ROWS * (COLS - K + 1) + (ROWS - K + 1) * COLS + 2 * (ROWS - K + 1) * (COLS - K + 1))
#define MAXCW (4 * K) /* at most K windows per direction through one cell */
#define NPLANES 7
#define WIN_SCORE 1.0e7f
#define BIG 1.0e6f
#define EXPORT __attribute__((visibility("default")))

/* ------------------------------------------------------------------------ */
/* 1. Tables                                                                 */
/* ------------------------------------------------------------------------ */

static uint16_t win_cells[NWIN][K];      /* the K cells of each window */
static uint16_t win_cellsum[NWIN];       /* sum of those cell indices */
static uint16_t cell_wins[NCELL][MAXCW]; /* the windows through each cell */
static uint8_t cell_nw[NCELL];
static uint64_t zobrist[2][NCELL];
static int tables_ready = 0;

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static inline double rand_unit(uint64_t *s) { return (splitmix64(s) >> 11) * (1.0 / 9007199254740992.0); }
static inline int rand_below(uint64_t *s, int n) { return (int)(rand_unit(s) * n); }

static void init_tables(void) {
    static const int dr[4] = {0, 1, 1, 1}, dc[4] = {1, 0, 1, -1};
    int w = 0;
    memset(cell_nw, 0, sizeof cell_nw);
    for (int d = 0; d < 4; d++)
        for (int r = 0; r < ROWS; r++)
            for (int c = 0; c < COLS; c++) {
                int er = r + dr[d] * (K - 1), ec = c + dc[d] * (K - 1);
                if (er < 0 || er >= ROWS || ec < 0 || ec >= COLS) continue;
                int sum = 0;
                for (int i = 0; i < K; i++) {
                    int cell = (r + dr[d] * i) * COLS + c + dc[d] * i;
                    win_cells[w][i] = (uint16_t)cell;
                    sum += cell;
                    cell_wins[cell][cell_nw[cell]++] = (uint16_t)w;
                }
                win_cellsum[w] = (uint16_t)sum;
                w++;
            }
    uint64_t s = 0x636F6E6E6563746Bull; /* fixed seed: hashes are the same in every run */
    for (int p = 0; p < 2; p++)
        for (int c = 0; c < NCELL; c++) zobrist[p][c] = splitmix64(&s);
    tables_ready = 1;
}

/* ------------------------------------------------------------------------ */
/* 2. Position                                                               */
/* ------------------------------------------------------------------------ */

typedef struct Pos {
    uint8_t cell[NCELL];   /* 0 empty, 1 or 2 */
    uint8_t height[COLS];  /* stones in each column = row of the next stone */
    uint8_t cnt[2][NWIN];  /* stones of player 1 and of player 2 in each window */
    uint16_t occ[NWIN];    /* sum of the occupied cell indices of each window */
    uint8_t to_move;       /* 1 or 2 */
    uint8_t winner;        /* 0 while playing, 1 or 2, 3 for a draw */
    int16_t ply;           /* stones on the board */
    int16_t last;          /* column of the last move, -1 if none (not restored by unplay) */
    uint64_t hash;
} Pos;

static void pos_clear(Pos *p) {
    memset(p, 0, sizeof *p);
    p->to_move = 1;
    p->last = -1;
}

/* Drop a stone for the side to move into a legal column. */
static inline void pos_play(Pos *p, int col) {
    int row = p->height[col], c = row * COLS + col, me = p->to_move;
    uint8_t *mine = p->cnt[me - 1];
    int won = 0;
    p->cell[c] = (uint8_t)me;
    p->height[col]++;
    p->ply++;
    p->last = (int16_t)col;
    p->hash ^= zobrist[me - 1][c];
    for (int i = 0; i < cell_nw[c]; i++) {
        int w = cell_wins[c][i];
        p->occ[w] += (uint16_t)c;
        won |= (++mine[w] == K);
    }
    p->winner = won ? (uint8_t)me : (p->ply == NCELL ? 3 : 0);
    p->to_move = (uint8_t)(3 - me);
}

/* Take back the top stone of a column (the search only takes back its own moves). */
static inline void pos_unplay(Pos *p, int col) {
    int row = --p->height[col], c = row * COLS + col, me = p->cell[c];
    uint8_t *mine = p->cnt[me - 1];
    p->cell[c] = 0;
    p->ply--;
    p->hash ^= zobrist[me - 1][c];
    for (int i = 0; i < cell_nw[c]; i++) {
        int w = cell_wins[c][i];
        p->occ[w] -= (uint16_t)c;
        mine[w]--;
    }
    p->winner = 0;
    p->to_move = (uint8_t)me;
}

/* Build a position from a grid (cells[r * COLS + c] in 0, 1, 2) that obeys gravity. */
static void pos_from_cells(Pos *p, const int8_t *cells, int to_move, int last) {
    pos_clear(p);
    for (int col = 0; col < COLS; col++) {
        int h = 0;
        while (h < ROWS && cells[h * COLS + col] != 0) h++;
        p->height[col] = (uint8_t)h;
    }
    for (int c = 0; c < NCELL; c++) {
        int v = cells[c];
        if (v != 1 && v != 2) continue;
        p->cell[c] = (uint8_t)v;
        p->ply++;
        p->hash ^= zobrist[v - 1][c];
        for (int i = 0; i < cell_nw[c]; i++) {
            int w = cell_wins[c][i];
            p->occ[w] += (uint16_t)c;
            if (++p->cnt[v - 1][w] == K) p->winner = (uint8_t)v;
        }
    }
    if (!p->winner && p->ply == NCELL) p->winner = 3;
    p->to_move = (uint8_t)to_move;
    p->last = (int16_t)last;
}

/* Would a stone of `who` on the empty cell c complete a window? */
static inline int completes(const Pos *p, int c, int who) {
    const uint8_t *a = p->cnt[who - 1], *b = p->cnt[2 - who];
    for (int i = 0; i < cell_nw[c]; i++) {
        int w = cell_wins[c][i];
        if (a[w] == K - 1 && b[w] == 0) return 1;
    }
    return 0;
}

static inline int legal_cols(const Pos *p, int *cols) {
    int n = 0;
    for (int col = 0; col < COLS; col++)
        if (p->height[col] < ROWS) cols[n++] = col;
    return n;
}

/* Mark every empty cell where a stone of `who` would complete a window. */
static inline void threat_cells(const Pos *p, int who, uint8_t *out) {
    const uint8_t *a = p->cnt[who - 1], *b = p->cnt[2 - who];
    for (int w = 0; w < NWIN; w++)
        if (a[w] == K - 1 && b[w] == 0) out[win_cellsum[w] - p->occ[w]] = 1;
}

/* ------------------------------------------------------------------------ */
/* 3. Features: the network input, from the view of the side to move         */
/* ------------------------------------------------------------------------ */
/*
 * NPLANES planes of NCELL bytes (0 or 1), plane-major, row 0 at the bottom:
 *   0  my stones
 *   1  the opponent's stones
 *   2  playable cells (the lowest empty cell of each column)
 *   3  my threats: empty cells where my stone would complete a line
 *   4  the opponent's threats
 *   5  all ones (marks the board, so zero padding shows the edge)
 *   6  all ones if I moved first in this game, else all zeros
 */
static void write_obs(const Pos *p, uint8_t *o) {
    int me = p->to_move, op = 3 - me;
    uint8_t *own = o, *opp = o + NCELL, *play = o + 2 * NCELL;
    for (int c = 0; c < NCELL; c++) {
        own[c] = p->cell[c] == me;
        opp[c] = p->cell[c] == op;
    }
    memset(play, 0, 3 * NCELL); /* planes 2, 3, 4 */
    for (int col = 0; col < COLS; col++)
        if (p->height[col] < ROWS) play[p->height[col] * COLS + col] = 1;
    threat_cells(p, me, o + 3 * NCELL);
    threat_cells(p, op, o + 4 * NCELL);
    memset(o + 5 * NCELL, 1, NCELL);
    memset(o + 6 * NCELL, me == 1, NCELL);
}

/* ------------------------------------------------------------------------ */
/* 4. Bots                                                                   */
/* ------------------------------------------------------------------------ */
/*
 * One bot, many styles. A move is chosen in this order:
 *   epsilon      chance of a random legal move
 *   p_win        chance to see and take an immediate win
 *   p_block      chance to see and block the opponent's immediate win
 *   mirror       chance to answer in the mirror column of the last move
 *   follow       chance to play on top of the last move
 *   vcf > 0      threat-space search (below): play a forced win if there is
 *                one, and never allow the opponent one if that can be helped
 *   playouts > 0 Monte Carlo tree search (below)
 *   depth > 0    alpha-beta search (below)
 *   otherwise    one-move heuristic: score each column, pick the best
 *                (temperature > 0: sample from a softmax of the scores)
 *
 * Heuristic score of a column (its landing cell c), for the side to move:
 *   for each window through c: if it holds no opponent stone,
 *   attack[n+1] - attack[n] (n = my stones in it); else if it holds none of
 *   mine, defense[m] (m = opponent stones in it); plus
 *   center * (1 - |col - mid| / mid) + stack * (my stones in the column)
 *   + low * (empty rows above c); minus BIG if avoid_gift and the cell above
 *   c wins for the opponent; minus lookahead * (the opponent's best score
 *   after the move).
 *
 * Search: negamax alpha-beta with iterative deepening and a small
 * transposition table. It always takes an immediate win, answers a single
 * threat at once (without spending depth), and scores a double threat as
 * lost. The leaf value, for the side to move, is
 *   L(me) - defense_ratio * L(opponent)
 * where L(x) sums attack[n] over the windows with n stones of x and none of
 * the other side. noise: the bot picks at random among the moves within
 * `noise` of the best score.
 *
 * With vcf > 0, a leaf where the side to move has a forced win by
 * threat-space search (below) is scored as won.
 *
 * Threat-space search ("victory by continuous fours", VCF, from Allis's
 * work on Gomoku): the attacker plays only moves that threaten to win at
 * once, so every reply of the defender is forced, and looks for a sequence
 * that ends in two threats at once (or a threat right above the defender's
 * forced block). Under gravity a threat forces a reply only if its cell is
 * playable, so the search is narrow and cheap; it finds wins far deeper than
 * alpha-beta does. vcf is the most attacker moves in a sequence.
 *
 * Monte Carlo tree search (UCT): `playouts` times, walk down the tree by the
 * upper confidence bound (exploration constant `uct`), add a node, and
 * finish the game with a fast playout policy (win if possible, else block,
 * else a random column that does not give the opponent a win). The bot
 * plays the most visited move.
 *
 * LEAF_VALUE is an extension point: a file that defines it and then
 * includes this one can give the search another leaf value.
 */
typedef struct {
    float attack[8];
    float defense[8];
    float center, stack, low, mirror, follow;
    float p_win, p_block, avoid_gift, lookahead;
    float epsilon, temperature, noise;
    float defense_ratio;
    int32_t depth;     /* 0: heuristic; > 0: search depth in plies */
    int32_t max_nodes; /* node budget per move for the search, 0 = none */
    int32_t vcf;       /* threat-space search: most attacker moves in a forced win, 0 = off */
    int32_t playouts;  /* Monte Carlo tree search: playouts per move, 0 = off */
    float uct;         /* Monte Carlo tree search: exploration constant */
} BotParams;

static inline int needs_search(const BotParams *b) { return b->depth > 0 || b->vcf > 0 || b->playouts > 0; }

static inline float cell_gain(const Pos *p, const BotParams *b, int c, int me) {
    const uint8_t *a = p->cnt[me - 1], *o = p->cnt[2 - me];
    float s = 0.0f;
    for (int i = 0; i < cell_nw[c]; i++) {
        int w = cell_wins[c][i];
        if (o[w] == 0)
            s += b->attack[a[w] + 1] - b->attack[a[w]];
        else if (a[w] == 0)
            s += b->defense[o[w]];
    }
    return s;
}

static int pick_best(const float *vals, const int *cols, int n, uint64_t *rng) {
    float best = vals[0];
    for (int i = 1; i < n; i++)
        if (vals[i] > best) best = vals[i];
    int ties[COLS], m = 0;
    for (int i = 0; i < n; i++)
        if (vals[i] >= best - 1e-6f * (1.0f + fabsf(best))) ties[m++] = cols[i];
    return ties[rand_below(rng, m)];
}

static int pick_softmax(const float *vals, const int *cols, int n, float temperature, uint64_t *rng) {
    /* scale by the spread of the scores that are not vetoed (-BIG) */
    float best = -INFINITY, mean = 0.0f, var = 0.0f;
    int m = 0;
    for (int i = 0; i < n; i++)
        if (vals[i] > -BIG / 2) { mean += vals[i]; m++; }
    if (m == 0) return pick_best(vals, cols, n, rng);
    mean /= m;
    for (int i = 0; i < n; i++)
        if (vals[i] > -BIG / 2) {
            var += (vals[i] - mean) * (vals[i] - mean);
            if (vals[i] > best) best = vals[i];
        }
    float scale = temperature * (sqrtf(var / m) + 1e-6f);
    double w[COLS], total = 0.0;
    for (int i = 0; i < n; i++) {
        w[i] = vals[i] > -BIG / 2 ? exp((vals[i] - best) / scale) : 0.0;
        total += w[i];
    }
    double u = rand_unit(rng) * total;
    for (int i = 0; i < n; i++) {
        u -= w[i];
        if (u <= 0.0 && w[i] > 0.0) return cols[i];
    }
    return pick_best(vals, cols, n, rng);
}

/* ---- search ---- */

#define TT_BITS 15
#define TT_SIZE (1 << TT_BITS)
enum { TT_EXACT = 1, TT_LOWER = 2, TT_UPPER = 3 };

typedef struct {
    uint64_t key;
    float value;
    uint32_t gen;
    int8_t depth, flag, move, pad;
} TTEntry;

typedef struct {        /* a node of the Monte Carlo tree: the position after `col` */
    int32_t first;      /* index of the first child, -1 until expanded */
    int32_t visits;
    float wins;         /* for `mover`, the player who played col: win 1, draw 0.5 */
    int8_t col, n_children, mover, result; /* result: the winner if the move ended the game (1, 2, 3 draw) */
} MNode;

typedef struct Search { /* the memory of one thread's searches */
    TTEntry tt[TT_SIZE];
    uint32_t gen;
    const BotParams *b;
    float att[8];      /* attack table used by the leaf value */
    float line[2];     /* L(player 1), L(player 2), kept up to date move by move */
    long nodes, max_nodes;
    int abort;
    long vcf_nodes;    /* nodes of the current threat-space search */
    MNode *tree;       /* Monte Carlo tree, allocated when first needed */
    long tree_cap;
} Search;

static void search_free(Search *s) {
    if (!s) return;
    free(s->tree);
    free(s);
}

static inline float line_value(const float *att, int mine, int theirs) { return theirs ? 0.0f : att[mine]; }

static void search_init_lines(Search *s, const Pos *p) {
    s->line[0] = s->line[1] = 0.0f;
    for (int w = 0; w < NWIN; w++) {
        s->line[0] += line_value(s->att, p->cnt[0][w], p->cnt[1][w]);
        s->line[1] += line_value(s->att, p->cnt[1][w], p->cnt[0][w]);
    }
}

static inline void search_play(Search *s, Pos *p, int col) {
    int c = p->height[col] * COLS + col;
    float d0 = 0.0f, d1 = 0.0f;
    for (int i = 0; i < cell_nw[c]; i++) {
        int w = cell_wins[c][i], a = p->cnt[0][w], b = p->cnt[1][w];
        d0 -= line_value(s->att, a, b);
        d1 -= line_value(s->att, b, a);
    }
    pos_play(p, col);
    for (int i = 0; i < cell_nw[c]; i++) {
        int w = cell_wins[c][i], a = p->cnt[0][w], b = p->cnt[1][w];
        d0 += line_value(s->att, a, b);
        d1 += line_value(s->att, b, a);
    }
    s->line[0] += d0;
    s->line[1] += d1;
}

static float leaf_value(Search *s, const Pos *p) {
    int me = p->to_move;
    return s->line[me - 1] - s->b->defense_ratio * s->line[2 - me];
}

#ifndef LEAF_VALUE
#define LEAF_VALUE leaf_value
#endif

/* Order the legal columns: the transposition-table move first, then by heuristic gain. */
static int order_moves(const Pos *p, const BotParams *b, int tt_move, int *cols) {
    int n = legal_cols(p, cols), me = p->to_move, op = 3 - me;
    float key[COLS];
    for (int i = 0; i < n; i++) {
        int col = cols[i], c = p->height[col] * COLS + col;
        float k = cell_gain(p, b, c, me) - 0.01f * abs(2 * col - (COLS - 1));
        if (c + COLS < NCELL && completes(p, c + COLS, op)) k -= BIG; /* gives the opponent a win */
        if (col == tt_move) k += 4 * BIG;
        key[i] = k;
    }
    for (int i = 1; i < n; i++) { /* insertion sort, n <= COLS */
        float kv = key[i];
        int cv = cols[i], j = i - 1;
        while (j >= 0 && key[j] < kv) {
            key[j + 1] = key[j];
            cols[j + 1] = cols[j];
            j--;
        }
        key[j + 1] = kv;
        cols[j + 1] = cv;
    }
    return n;
}

/* ---- threat-space search ---- */

#define VCF_MAX_NODES 4096 /* per call: a forced win that needs more is not found */

static inline int playable(const Pos *p, int c) { return p->height[c % COLS] == c / COLS; }

/* `who` just put a stone on cell c. The playable cells where `who` now wins at once (up to 2), and how many. */
static int new_threats(const Pos *p, int c, int who, int *cells) {
    const uint8_t *a = p->cnt[who - 1], *o = p->cnt[2 - who];
    int n = 0;
    if (c + COLS < NCELL && completes(p, c + COLS, who)) cells[n++] = c + COLS; /* the cell above, now playable */
    for (int i = 0; i < cell_nw[c]; i++) {
        int w = cell_wins[c][i];
        if (a[w] != K - 1 || o[w] != 0) continue;
        int e = win_cellsum[w] - p->occ[w]; /* the window's empty cell */
        if (playable(p, e) && (n == 0 || cells[0] != e)) {
            cells[n++] = e;
            if (n == 2) break;
        }
    }
    return n;
}

/* Can the side to move force a win with at most `depth` threatening moves? first: its first move. */
static int vcf(Search *s, Pos *p, int depth, int *first) {
    int me = p->to_move, op = 3 - me, forced = -1, cols[COLS], n;
    if (++s->vcf_nodes > VCF_MAX_NODES) return 0;
    for (int col = 0; col < COLS; col++) {
        int h = p->height[col];
        if (h >= ROWS) continue;
        if (completes(p, h * COLS + col, me)) {
            if (first) *first = col;
            return 1;
        }
        if (completes(p, h * COLS + col, op)) {
            if (forced >= 0) return 0; /* two threats against us */
            forced = col;
        }
    }
    if (depth <= 0) return 0;
    if (forced >= 0) {
        cols[0] = forced; /* we must block, and the block must threaten */
        n = 1;
    } else {
        n = legal_cols(p, cols);
    }
    for (int i = 0; i < n; i++) {
        int col = cols[i], c = p->height[col] * COLS + col, t[2], win = 0;
        if (c + COLS < NCELL && completes(p, c + COLS, op)) continue; /* would give the opponent a win */
        pos_play(p, col);
        int nt = new_threats(p, c, me, t);
        if (nt > 0 && !completes(p, t[0], op) && (nt == 1 || !completes(p, t[1], op))) {
            if (nt == 2) {
                win = 1; /* two threats: the opponent can block only one */
            } else {
                int bc = t[0] % COLS; /* the only reply: block */
                pos_play(p, bc);
                win = vcf(s, p, depth - 1, NULL);
                pos_unplay(p, bc);
            }
        }
        pos_unplay(p, col);
        if (win) {
            if (first) *first = col;
            return 1;
        }
    }
    return 0;
}

/* vcf() with a fresh node count, which is added to the search's node count. */
static int vcf_top(Search *s, Pos *p, int depth, int *first) {
    s->vcf_nodes = 0;
    int r = vcf(s, p, depth, first);
    s->nodes += s->vcf_nodes;
    return r;
}

/*
 * Before a move: a forced win for the side to move (returns its column), or
 * -1 and ok[i] = 0 for the columns cols[i] after which the opponent has a
 * forced win (all stay ok if every column allows one).
 */
static int vcf_root(Search *s, Pos *p, int depth, const int *cols, int n, uint8_t *ok) {
    int win = -1, n_ok = 0;
    if (vcf_top(s, p, depth, &win)) return win;
    for (int i = 0; i < n; i++) {
        pos_play(p, cols[i]);
        ok[i] = p->winner != 0 || !vcf_top(s, p, depth, NULL);
        pos_unplay(p, cols[i]);
        n_ok += ok[i];
    }
    if (n_ok == 0) memset(ok, 1, (size_t)n);
    return -1;
}

static float negamax(Search *s, Pos *p, int depth, float alpha, float beta, int ply) {
    if (s->abort) return 0.0f;
    if (s->max_nodes && ++s->nodes > s->max_nodes) {
        s->abort = 1;
        return 0.0f;
    }
    if (p->winner) return p->winner == 3 ? 0.0f : -(WIN_SCORE - ply); /* the last mover won */
    int me = p->to_move, op = 3 - me, cols[COLS], n, threat_col = -1, threats = 0;
    for (int col = 0; col < COLS; col++) {
        int h = p->height[col];
        if (h >= ROWS) continue;
        if (completes(p, h * COLS + col, me)) return WIN_SCORE - ply - 1;
        if (completes(p, h * COLS + col, op)) { threats++; threat_col = col; }
    }
    if (threats >= 2) return -(WIN_SCORE - ply - 2);
    if (threats == 0 && depth <= 0) {
        if (s->b->vcf > 0 && vcf_top(s, p, s->b->vcf, NULL)) return WIN_SCORE - ply - 2 * s->b->vcf;
        return LEAF_VALUE(s, p);
    }

    float alpha0 = alpha;
    TTEntry *e = &s->tt[p->hash & (TT_SIZE - 1)];
    int tt_move = -1;
    if (e->gen == s->gen && e->key == p->hash) {
        tt_move = e->move;
        if (e->depth >= depth) {
            if (e->flag == TT_EXACT) return e->value;
            if (e->flag == TT_LOWER && e->value > alpha) alpha = e->value;
            if (e->flag == TT_UPPER && e->value < beta) beta = e->value;
            if (alpha >= beta) return e->value;
        }
    }
    if (threats == 1) { /* forced: block, without spending depth */
        cols[0] = threat_col;
        n = 1;
    } else {
        n = order_moves(p, s->b, tt_move, cols);
        depth--;
    }
    float best = -INFINITY;
    int best_move = cols[0];
    for (int i = 0; i < n; i++) {
        float saved0 = s->line[0], saved1 = s->line[1];
        search_play(s, p, cols[i]);
        float v = -negamax(s, p, depth, -beta, -alpha, ply + 1);
        pos_unplay(p, cols[i]);
        s->line[0] = saved0;
        s->line[1] = saved1;
        if (s->abort) return 0.0f;
        if (v > best) { best = v; best_move = cols[i]; }
        if (v > alpha) alpha = v;
        if (alpha >= beta) break;
    }
    if (threats == 0) depth++;
    e->key = p->hash;
    e->gen = s->gen;
    e->value = best;
    e->depth = (int8_t)depth;
    e->move = (int8_t)best_move;
    e->flag = best <= alpha0 ? TT_UPPER : (best >= beta ? TT_LOWER : TT_EXACT);
    return best;
}

/* Keep the columns with allowed[col] (all if allowed is NULL). Returns how many are left. */
static int keep_allowed(int *cols, int n, const uint8_t *allowed) {
    if (!allowed) return n;
    int m = 0;
    for (int i = 0; i < n; i++)
        if (allowed[cols[i]]) cols[m++] = cols[i];
    return m;
}

/*
 * Iterative deepening from the root, up to b->depth plies or b->max_nodes
 * nodes, over the columns with allowed[col] (all if NULL). Writes the
 * columns whose value is within `margin` of the best (from the deepest
 * finished iteration) to cand, and returns how many; 0 if not even depth 1
 * finished. The position is restored on return.
 */
static int search_root(Search *s, Pos *p, const BotParams *b, float margin, const uint8_t *allowed, int *cand) {
    int n = 0, done_n = 0, done_cols[COLS], cols[COLS], exact[COLS], done_exact[COLS];
    float vals[COLS], done_vals[COLS], done_best = -INFINITY;
    s->b = b;
    memcpy(s->att, b->attack, sizeof s->att);
    s->gen++;
    s->nodes = 0;
    s->max_nodes = b->max_nodes;
    s->abort = 0;
    search_init_lines(s, p);
    for (int depth = 1; depth <= b->depth; depth++) {
        n = keep_allowed(cols, order_moves(p, b, done_n ? done_cols[0] : -1, cols), allowed);
        float best = -INFINITY;
        int bi = 0;
        for (int i = 0; i < n; i++) {
            /* the first move gets a full window; the others only need to show they are within margin */
            float alpha = best == -INFINITY ? -INFINITY : best - margin - 1e-3f;
            float saved0 = s->line[0], saved1 = s->line[1];
            search_play(s, p, cols[i]);
            float v = -negamax(s, p, depth - 1, -INFINITY, -alpha, 1);
            pos_unplay(p, cols[i]);
            s->line[0] = saved0;
            s->line[1] = saved1;
            if (s->abort) break;
            vals[i] = v;
            exact[i] = alpha == -INFINITY || v > alpha; /* else v is only an upper bound */
            if (v > best) { best = v; bi = i; }
        }
        if (s->abort) break;
        done_n = n; /* keep this iteration, its best move first (the next iteration searches it first) */
        done_best = best;
        for (int i = 0; i < n; i++) {
            done_cols[i] = cols[i];
            done_vals[i] = vals[i];
            done_exact[i] = exact[i];
        }
        done_cols[bi] = cols[0];
        done_vals[bi] = vals[0];
        done_exact[bi] = exact[0];
        done_cols[0] = cols[bi];
        done_vals[0] = vals[bi];
        done_exact[0] = exact[bi];
        if (best >= WIN_SCORE - 1000 || best <= -(WIN_SCORE - 1000)) break; /* decided */
    }
    int m = 0; /* the moves with an exact value within margin of the best (the best move always qualifies) */
    for (int i = 0; i < done_n; i++)
        if (i == 0 || (done_exact[i] && done_vals[i] >= done_best - margin)) cand[m++] = done_cols[i];
    return m;
}

/* The search's move: at random among the moves within b->noise of the best. */
static int search_move(Search *s, Pos *p, const BotParams *b, const uint8_t *allowed, uint64_t *rng) {
    int cand[COLS], m = search_root(s, p, b, b->noise > 0 ? b->noise : 0.0f, allowed, cand);
    if (m == 0) { /* not even depth 1 finished: the best move by the move order */
        m = keep_allowed(cand, order_moves(p, b, -1, cand), allowed);
        return m ? cand[0] : -1;
    }
    return cand[rand_below(rng, m)];
}

static int heuristic_move(Pos *p, const BotParams *b, const int *cols, int n, uint64_t *rng) {
    int me = p->to_move, op = 3 - me;
    float vals[COLS], mid = (COLS - 1) / 2.0f;
    for (int i = 0; i < n; i++) {
        int col = cols[i], c = p->height[col] * COLS + col;
        float v = cell_gain(p, b, c, me);
        v += b->center * (1.0f - fabsf(col - mid) / mid);
        if (b->stack != 0.0f) {
            int mine = 0;
            for (int r = 0; r < p->height[col]; r++) mine += p->cell[r * COLS + col] == me;
            v += b->stack * mine;
        }
        v += b->low * (ROWS - p->height[col]);
        if (b->avoid_gift > 0.0f && c + COLS < NCELL && completes(p, c + COLS, op)) v -= BIG;
        vals[i] = v;
    }
    if (b->lookahead != 0.0f) {
        for (int i = 0; i < n; i++) {
            if (vals[i] <= -BIG / 2) continue;
            pos_play(p, cols[i]);
            if (!p->winner) {
                float worst = 0.0f;
                for (int col = 0; col < COLS; col++) {
                    int h = p->height[col];
                    if (h >= ROWS) continue;
                    float g = cell_gain(p, b, h * COLS + col, op);
                    if (g > worst) worst = g;
                }
                vals[i] -= b->lookahead * worst;
            }
            pos_unplay(p, cols[i]);
        }
    }
    return b->temperature > 0.0f ? pick_softmax(vals, cols, n, b->temperature, rng) : pick_best(vals, cols, n, rng);
}

/* ---- Monte Carlo tree search ---- */

/*
 * A playout keeps, for each player and each empty cell, the number of
 * windows that the player would complete there (thr), and updates it move
 * by move, so the policy reads wins and blocks off the playable cells.
 */
static void playout_init(const Pos *p, uint8_t thr[2][NCELL]) {
    memset(thr, 0, 2 * NCELL);
    for (int w = 0; w < NWIN; w++)
        for (int who = 0; who < 2; who++)
            if (p->cnt[who][w] == K - 1 && p->cnt[1 - who][w] == 0) thr[who][win_cellsum[w] - p->occ[w]]++;
}

static inline void playout_play(Pos *p, int col, uint8_t thr[2][NCELL]) {
    int c = p->height[col] * COLS + col, me = p->to_move - 1, op = 1 - me;
    for (int i = 0; i < cell_nw[c]; i++) {
        int w = cell_wins[c][i], a = p->cnt[me][w], b = p->cnt[op][w];
        if (b == K - 1 && a == 0) thr[op][c]--;                                  /* blocked */
        if (a == K - 2 && b == 0) thr[me][win_cellsum[w] - p->occ[w] - c]++;     /* a new threat */
    }
    pos_play(p, col);
}

/* Finish the game with the playout policy. Returns the winner (1, 2, or 3 for a draw). */
static int playout(Pos *p, uint64_t *rng) {
    uint8_t thr[2][NCELL];
    playout_init(p, thr);
    while (!p->winner) {
        int me = p->to_move - 1, op = 1 - me, cols[COLS], n = 0, block = -1, col = -1;
        for (int c0 = 0; c0 < COLS; c0++) {
            int h = p->height[c0], c = h * COLS + c0;
            if (h >= ROWS) continue;
            if (thr[me][c]) { col = c0; break; }    /* win */
            if (thr[op][c] && block < 0) block = c0;
            cols[n++] = c0;
        }
        if (col < 0) col = block;
        for (int tries = 0; col < 0 && tries < 4; tries++) { /* a random column that does not give a win */
            int c0 = cols[rand_below(rng, n)], c = p->height[c0] * COLS + c0;
            if (c + COLS >= NCELL || !thr[op][c + COLS]) col = c0;
        }
        if (col < 0) col = cols[rand_below(rng, n)];
        playout_play(p, col, thr);
    }
    return p->winner;
}

/* Add the children of node x (position p) to the tree. */
static void mcts_expand(Search *s, long *used, int x, const Pos *p, const int *cols, int n) {
    MNode *t = s->tree;
    t[x].first = (int32_t)*used;
    t[x].n_children = (int8_t)n;
    for (int i = 0; i < n; i++) {
        MNode *ch = &t[(*used)++];
        memset(ch, 0, sizeof *ch);
        ch->first = -1;
        ch->col = (int8_t)cols[i];
        ch->mover = (int8_t)p->to_move;
    }
}

/* UCT over the root columns cols[0..n-1]; returns the most visited. */
static int mcts_move(Search *s, Pos *p, const BotParams *b, const int *cols, int n, uint64_t *rng) {
    long need = 1 + n + (long)b->playouts * COLS, used = 1;
    if (s->tree_cap < need) {
        free(s->tree);
        s->tree = (MNode *)malloc(sizeof(MNode) * (size_t)need);
        s->tree_cap = s->tree ? need : 0;
        if (!s->tree) return cols[0];
    }
    MNode *t = s->tree;
    memset(&t[0], 0, sizeof t[0]);
    mcts_expand(s, &used, 0, p, cols, n);
    int path[NCELL + 2];
    Pos w;
    for (int it = 0; it < b->playouts; it++) {
        memcpy(&w, p, sizeof w);
        int x = 0, len = 0, result = 0;
        path[len++] = 0;
        for (;;) {
            if (t[x].result) { result = t[x].result; break; }
            if (t[x].first < 0) { /* a leaf: expand it on its second visit, then play out */
                int lc[COLS], ln = legal_cols(&w, lc);
                if (t[x].visits > 0 && used + ln <= s->tree_cap) {
                    mcts_expand(s, &used, x, &w, lc, ln);
                    x = t[x].first + rand_below(rng, ln);
                    path[len++] = x;
                    pos_play(&w, t[x].col);
                    if (w.winner) { t[x].result = (int8_t)w.winner; result = w.winner; break; }
                }
                result = playout(&w, rng);
                break;
            }
            /* select: an unvisited child first, else the highest upper confidence bound */
            int best = -1;
            float best_u = -INFINITY, log_n = logf((float)t[x].visits + 1.0f);
            for (int i = 0; i < t[x].n_children; i++) {
                const MNode *ch = &t[t[x].first + i];
                if (ch->visits == 0) { best = t[x].first + i; break; }
                float u = ch->wins / ch->visits + b->uct * sqrtf(log_n / ch->visits);
                if (u > best_u) { best_u = u; best = t[x].first + i; }
            }
            x = best;
            path[len++] = x;
            pos_play(&w, t[x].col);
            if (w.winner) t[x].result = (int8_t)w.winner;
        }
        for (int i = 0; i < len; i++) {
            MNode *v = &t[path[i]];
            v->visits++;
            v->wins += result == 3 ? 0.5f : (result == v->mover ? 1.0f : 0.0f);
        }
    }
    int best = 0;
    for (int i = 1; i < n; i++)
        if (t[1 + i].visits > t[1 + best].visits) best = i;
    return t[1 + best].col;
}

/* The bot's move in position p (not over). p is unchanged on return. s: search memory (may be NULL unless needs_search(b)). */
static int bot_move(Search *s, Pos *p, const BotParams *b, uint64_t *rng) {
    int cols[COLS], n = legal_cols(p, cols), me = p->to_move, op = 3 - me;
    if (n == 1) return cols[0];
    if (b->epsilon > 0 && rand_unit(rng) < b->epsilon) return cols[rand_below(rng, n)];
    int hits[COLS], m = 0;
    if (b->p_win > 0 && rand_unit(rng) < b->p_win) {
        for (int i = 0; i < n; i++)
            if (completes(p, p->height[cols[i]] * COLS + cols[i], me)) hits[m++] = cols[i];
        if (m) return hits[rand_below(rng, m)];
    }
    if (b->p_block > 0 && rand_unit(rng) < b->p_block) {
        for (int i = 0; i < n; i++)
            if (completes(p, p->height[cols[i]] * COLS + cols[i], op)) hits[m++] = cols[i];
        if (m) return hits[rand_below(rng, m)];
    }
    if (p->last >= 0) {
        int mc = COLS - 1 - p->last;
        if (b->mirror > 0 && p->height[mc] < ROWS && rand_unit(rng) < b->mirror) return mc;
        if (b->follow > 0 && p->height[p->last] < ROWS && rand_unit(rng) < b->follow) return p->last;
    }
    uint8_t *allowed = NULL, ok[COLS], by_col[COLS];
    if (b->vcf > 0) { /* take a forced win; avoid the moves that allow the opponent one */
        int win = vcf_root(s, p, b->vcf, cols, n, ok);
        if (win >= 0) return win;
        memset(by_col, 0, sizeof by_col);
        for (int i = 0; i < n; i++) by_col[cols[i]] = ok[i];
        n = keep_allowed(cols, n, by_col);
        allowed = by_col;
    }
    if (b->playouts > 0) return mcts_move(s, p, b, cols, n, rng);
    if (b->depth > 0) {
        int col = search_move(s, p, b, allowed, rng);
        if (col >= 0) return col;
    }
    return heuristic_move(p, b, cols, n, rng);
}

/* ------------------------------------------------------------------------ */
/* 5. Env: many games at once                                                */
/* ------------------------------------------------------------------------ */
/*
 * Each game has a learner (the network being trained) and an opponent. The
 * opponent is an "opponent kind": 0 .. n_bots-1 are C bots, and
 * n_bots .. n_kinds-1 are external players (Python nets, for example frozen
 * copies of the learner). C bots move inside the env; when an external
 * player is to move, the game waits until Python sends its move.
 *
 * A step plays the learner's move in every game where the learner is to
 * move, then the bots' replies, until the learner is to move again or the
 * game waits for an external move. A game that ends records its result and,
 * with autoreset, starts again at once: a random opponent kind (drawn with
 * the env's weights), a random color for the learner, and a random opening
 * of `opening_plies` moves in the middle half of the board.
 *
 * Every game has its own random stream, and games never share state, so the
 * results do not depend on the number of threads.
 */
typedef struct {
    Pos pos;
    uint64_t rng;
    int8_t side;      /* the learner's color */
    int8_t waiting;   /* waiting for an external move */
    int8_t done;      /* over and not restarted (autoreset off) */
    int8_t ended;     /* a game the learner played in ended since the last observe */
    int8_t moved;     /* the learner has moved in the current game */
    int16_t opp;      /* opponent kind */
    int16_t ended_opp;
    float reward;     /* result of the game that ended, for the learner */
    int16_t ended_len;
    int16_t pad;
} Game;

typedef struct Env Env;
typedef void (*GameFn)(Env *e, int i, int t); /* game i, on thread t */

struct Env {
    int n, n_bots, n_kinds, opening_plies, autoreset;
    Game *g;
    BotParams *bots;
    Search **search; /* search memory, one per thread, allocated when first needed */
    double *cdf;     /* cumulative weights over the opponent kinds */
    /* arguments of the current parallel call */
    const int32_t *actions;
    uint8_t *obs;
    uint8_t *mask;
    /* thread pool */
    int n_threads;
    int next_game; /* the next game for a thread to claim (run_block) */
#if HAVE_THREADS
    pthread_t *threads;
    pthread_mutex_t mu;
    pthread_cond_t start, finish;
    GameFn job;
    long generation;
    int running, quit;
#endif
};

static void new_game(Env *e, Game *g) {
    Pos *p = &g->pos;
    pos_clear(p);
    double u = rand_unit(&g->rng) * e->cdf[e->n_kinds - 1];
    int kind = 0;
    while (kind < e->n_kinds - 1 && u >= e->cdf[kind]) kind++;
    g->opp = (int16_t)kind;
    g->side = (int8_t)(1 + rand_below(&g->rng, 2));
    int lo = COLS / 4, hi = COLS - COLS / 4;
    for (int attempt = 0; attempt < 100; attempt++) { /* an opening that ends the game is drawn again */
        pos_clear(p);
        for (int i = 0; i < e->opening_plies && !p->winner; i++) {
            int col = lo + rand_below(&g->rng, hi - lo);
            if (p->height[col] < ROWS) pos_play(p, col);
        }
        if (!p->winner) break;
    }
    if (p->winner) pos_clear(p); /* (only with absurdly long openings) */
    g->moved = 0;
    g->waiting = 0;
    g->done = 0;
}

/* Play until the learner is to move, the game waits for an external move, or (no autoreset) it is over. */
static void advance(Env *e, Game *g, int t) {
    if (g->done) return; /* over, and not restarted: nothing more to report */
    for (;;) {
        Pos *p = &g->pos;
        if (p->winner) {
            if (g->moved) { /* a game the learner never moved in has no result for it */
                g->ended = 1;
                g->ended_opp = g->opp;
                g->ended_len = p->ply;
                g->reward = p->winner == 3 ? 0.0f : (p->winner == g->side ? 1.0f : -1.0f);
            }
            if (!e->autoreset) {
                g->done = 1;
                g->waiting = 0;
                return;
            }
            new_game(e, g);
            continue;
        }
        if (p->to_move == g->side) return;
        if (g->opp >= e->n_bots) {
            g->waiting = 1;
            return;
        }
        const BotParams *b = &e->bots[g->opp];
        if (needs_search(b) && !e->search[t]) e->search[t] = (Search *)calloc(1, sizeof(Search));
        pos_play(p, bot_move(e->search[t], p, b, &g->rng));
    }
}

static void apply_move(Env *e, Game *g, int col, int t) {
    Pos *p = &g->pos;
    g->moved = 1;
    if (col < 0 || col >= COLS || p->height[col] >= ROWS)
        p->winner = (uint8_t)(3 - p->to_move); /* an illegal move loses */
    else
        pos_play(p, col);
    advance(e, g, t);
}

static void job_step(Env *e, int i, int t) {
    Game *g = &e->g[i];
    if (g->done || g->waiting) return;
    apply_move(e, g, e->actions[i], t);
}

static void job_advance(Env *e, int i, int t) { advance(e, &e->g[i], t); }

static void job_observe(Env *e, int i, int t) {
    (void)t;
    Game *g = &e->g[i];
    uint8_t *o = e->obs + (size_t)i * NPLANES * NCELL;
    uint8_t *m = e->mask + (size_t)i * COLS;
    if (g->done || g->waiting) {
        memset(o, 0, NPLANES * NCELL);
        memset(m, 0, COLS);
        return;
    }
    write_obs(&g->pos, o);
    for (int c = 0; c < COLS; c++) m[c] = g->pos.height[c] < ROWS;
}

/*
 * Run fn on the games, in chunks that the threads claim as they go, so a
 * thread with slow bots in its games does not hold up the others. The
 * result does not depend on which thread plays a game.
 */
#define CHUNK 4
static void run_block(Env *e, GameFn fn, int t) {
    for (;;) {
        int lo = __atomic_fetch_add(&e->next_game, CHUNK, __ATOMIC_RELAXED);
        if (lo >= e->n) return;
        int hi = lo + CHUNK < e->n ? lo + CHUNK : e->n;
        for (int i = lo; i < hi; i++) fn(e, i, t);
    }
}

#if HAVE_THREADS
typedef struct {
    Env *e;
    int t;
} WorkerArg;

static void *worker(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    Env *e = wa->e;
    int t = wa->t;
    free(wa);
    long seen = 0;
    for (;;) {
        pthread_mutex_lock(&e->mu);
        while (e->generation == seen && !e->quit) pthread_cond_wait(&e->start, &e->mu);
        if (e->quit) {
            pthread_mutex_unlock(&e->mu);
            return NULL;
        }
        seen = e->generation;
        GameFn fn = e->job;
        pthread_mutex_unlock(&e->mu);
        run_block(e, fn, t);
        pthread_mutex_lock(&e->mu);
        if (--e->running == 0) pthread_cond_signal(&e->finish);
        pthread_mutex_unlock(&e->mu);
    }
}
#endif

static void run_all(Env *e, GameFn fn) {
#if HAVE_THREADS
    if (e->n_threads > 1) {
        pthread_mutex_lock(&e->mu);
        e->job = fn;
        e->next_game = 0;
        e->running = e->n_threads - 1;
        e->generation++;
        pthread_cond_broadcast(&e->start);
        pthread_mutex_unlock(&e->mu);
        run_block(e, fn, 0); /* this thread works too */
        pthread_mutex_lock(&e->mu);
        while (e->running > 0) pthread_cond_wait(&e->finish, &e->mu);
        pthread_mutex_unlock(&e->mu);
        return;
    }
#endif
    e->next_game = 0;
    run_block(e, fn, 0);
}

/* ------------------------------------------------------------------------ */
/* 6. Exports                                                                */
/* ------------------------------------------------------------------------ */

/* Sizes, so Python can check that it agrees with this build. */
EXPORT void ck_info(int32_t *out) {
    if (!tables_ready) init_tables();
    out[0] = ROWS;
    out[1] = COLS;
    out[2] = K;
    out[3] = NWIN;
    out[4] = NPLANES;
    out[5] = (int32_t)sizeof(BotParams);
    out[6] = HAVE_THREADS;
}

EXPORT void ck_init(void) {
    if (!tables_ready) init_tables();
}

/* Input planes for B positions: cells (B, NCELL) int8, to_move (B,) int8 -> out (B, NPLANES, NCELL) uint8. */
EXPORT void ck_encode(const int8_t *cells, const int8_t *to_move, int32_t b, uint8_t *out) {
    if (!tables_ready) init_tables();
    Pos p;
    for (int i = 0; i < b; i++) {
        pos_from_cells(&p, cells + (size_t)i * NCELL, to_move[i], -1);
        write_obs(&p, out + (size_t)i * NPLANES * NCELL);
    }
}

/* The bot's column for one position. rng: the bot's random state (updated). */
EXPORT int32_t ck_bot_move(const int8_t *cells, int32_t to_move, int32_t last, const BotParams *b, uint64_t *rng) {
    if (!tables_ready) init_tables();
    static _Thread_local Search *s = NULL; /* one per calling thread, kept for the life of the thread */
    Pos p;
    pos_from_cells(&p, cells, to_move, last);
    if (p.winner) return -1;
    if (needs_search(b) && !s) s = (Search *)calloc(1, sizeof(Search));
    return bot_move(s, &p, b, rng);
}

/* Winner of a grid: 0 none, 1 or 2, 3 draw (full board), -1 if both have a line. */
EXPORT int32_t ck_winner(const int8_t *cells) {
    if (!tables_ready) init_tables();
    Pos p;
    pos_from_cells(&p, cells, 1, -1);
    int one = 0, two = 0;
    for (int w = 0; w < NWIN; w++) {
        one |= p.cnt[0][w] == K;
        two |= p.cnt[1][w] == K;
    }
    if (one && two) return -1;
    return one ? 1 : two ? 2 : (p.ply == NCELL ? 3 : 0);
}

EXPORT Env *env_new(int32_t n, uint64_t seed, int32_t n_threads) {
    if (!tables_ready) init_tables();
    Env *e = (Env *)calloc(1, sizeof(Env));
    e->n = n;
    e->g = (Game *)calloc((size_t)n, sizeof(Game));
    e->n_bots = 0;
    e->n_kinds = 1;
    e->cdf = (double *)calloc(1, sizeof(double));
    e->cdf[0] = 1.0;
    e->opening_plies = 2;
    e->autoreset = 1;
    uint64_t s = seed;
    for (int i = 0; i < n; i++) {
        e->g[i].rng = splitmix64(&s);
        pos_clear(&e->g[i].pos);
    }
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n) n_threads = n > 0 ? n : 1;
    e->n_threads = HAVE_THREADS ? n_threads : 1;
    e->search = (Search **)calloc((size_t)e->n_threads, sizeof(Search *));
#if HAVE_THREADS
    pthread_mutex_init(&e->mu, NULL);
    pthread_cond_init(&e->start, NULL);
    pthread_cond_init(&e->finish, NULL);
    e->threads = (pthread_t *)calloc((size_t)e->n_threads, sizeof(pthread_t));
    for (int t = 1; t < e->n_threads; t++) {
        WorkerArg *wa = (WorkerArg *)malloc(sizeof(WorkerArg));
        wa->e = e;
        wa->t = t;
        pthread_create(&e->threads[t], NULL, worker, wa);
    }
#endif
    return e;
}

EXPORT void env_free(Env *e) {
    if (!e) return;
#if HAVE_THREADS
    pthread_mutex_lock(&e->mu);
    e->quit = 1;
    pthread_cond_broadcast(&e->start);
    pthread_mutex_unlock(&e->mu);
    for (int t = 1; t < e->n_threads; t++) pthread_join(e->threads[t], NULL);
    free(e->threads);
    pthread_mutex_destroy(&e->mu);
    pthread_cond_destroy(&e->start);
    pthread_cond_destroy(&e->finish);
#endif
    for (int t = 0; t < e->n_threads; t++) search_free(e->search[t]);
    free(e->search);
    free(e->g);
    free(e->bots);
    free(e->cdf);
    free(e);
}

/* The C bots (kinds 0 .. n_bots-1) and the weights of all n_kinds opponent kinds. */
EXPORT void env_set_opponents(Env *e, const BotParams *bots, int32_t n_bots, const double *weights, int32_t n_kinds) {
    free(e->bots);
    e->bots = (BotParams *)malloc(sizeof(BotParams) * (size_t)(n_bots > 0 ? n_bots : 1));
    if (n_bots > 0) memcpy(e->bots, bots, sizeof(BotParams) * (size_t)n_bots);
    e->n_bots = n_bots;
    free(e->cdf);
    e->n_kinds = n_kinds;
    e->cdf = (double *)malloc(sizeof(double) * (size_t)n_kinds);
    double total = 0.0;
    for (int k = 0; k < n_kinds; k++) {
        total += weights[k] > 0 ? weights[k] : 0.0;
        e->cdf[k] = total;
    }
}

EXPORT void env_set_options(Env *e, int32_t opening_plies, int32_t autoreset) {
    e->opening_plies = opening_plies;
    e->autoreset = autoreset;
}

/* Start a new random game in every slot. */
EXPORT void env_reset_all(Env *e) {
    for (int i = 0; i < e->n; i++) {
        new_game(e, &e->g[i]);
        e->g[i].ended = 0;
    }
    run_all(e, job_advance);
}

/* Start a given game in slot i: an opening, the learner's color and the opponent kind. */
EXPORT void env_reset_game(Env *e, int32_t i, const int32_t *opening, int32_t plies, int32_t side, int32_t opp) {
    Game *g = &e->g[i];
    pos_clear(&g->pos);
    for (int j = 0; j < plies; j++)
        if (!g->pos.winner && opening[j] >= 0 && opening[j] < COLS && g->pos.height[opening[j]] < ROWS)
            pos_play(&g->pos, opening[j]);
    g->side = (int8_t)side;
    g->opp = (int16_t)opp;
    g->waiting = g->done = g->ended = 0;
    g->moved = 1; /* a given game always reports its result, even if the opening decided it */
    advance(e, g, 0);
}

/* The learner's move in every game where the learner is to move (actions: n columns). */
EXPORT void env_step(Env *e, const int32_t *actions) {
    e->actions = actions;
    run_all(e, job_step);
}

/* Games waiting for an external move: their indices, opponent kinds and inputs (from the opponent's view). */
EXPORT int32_t env_waiting(Env *e, int32_t *idx, int16_t *kind, uint8_t *obs, uint8_t *mask) {
    int m = 0;
    for (int i = 0; i < e->n; i++) {
        Game *g = &e->g[i];
        if (!g->waiting) continue;
        idx[m] = i;
        kind[m] = g->opp;
        if (obs) write_obs(&g->pos, obs + (size_t)m * NPLANES * NCELL);
        if (mask)
            for (int c = 0; c < COLS; c++) mask[(size_t)m * COLS + c] = g->pos.height[c] < ROWS;
        m++;
    }
    return m;
}

/* The external players' moves in games idx[0..m-1]; then play on as in env_step. */
EXPORT void env_step_external(Env *e, const int32_t *idx, const int32_t *actions, int32_t m) {
    for (int j = 0; j < m; j++) {
        Game *g = &e->g[idx[j]];
        if (!g->waiting) continue;
        g->waiting = 0;
        Pos *p = &g->pos;
        int col = actions[j];
        if (col < 0 || col >= COLS || p->height[col] >= ROWS)
            p->winner = (uint8_t)(3 - p->to_move);
        else
            pos_play(p, col);
    }
    run_all(e, job_advance);
}

/*
 * The learner's inputs and legal columns (zeros where the learner is not to
 * move), and the games that ended since the last call: ended[i], the reward
 * for the learner, the opponent kind and the number of moves.
 */
EXPORT void env_observe(Env *e, uint8_t *obs, uint8_t *mask, float *reward, uint8_t *ended, int16_t *ended_opp,
                        int16_t *ended_len, uint8_t *done) {
    e->obs = obs;
    e->mask = mask;
    run_all(e, job_observe);
    for (int i = 0; i < e->n; i++) {
        Game *g = &e->g[i];
        reward[i] = g->ended ? g->reward : 0.0f;
        ended[i] = (uint8_t)g->ended;
        ended_opp[i] = g->ended ? g->ended_opp : -1;
        ended_len[i] = g->ended ? g->ended_len : 0;
        done[i] = (uint8_t)g->done;
        g->ended = 0;
    }
}

/* The boards: cells (n, NCELL) int8, side to move, learner's color, opponent kind, winner. */
EXPORT void env_boards(Env *e, int8_t *cells, int8_t *to_move, int8_t *side, int16_t *opp, int8_t *winner) {
    for (int i = 0; i < e->n; i++) {
        Game *g = &e->g[i];
        for (int c = 0; c < NCELL; c++) cells[(size_t)i * NCELL + c] = (int8_t)g->pos.cell[c];
        to_move[i] = (int8_t)g->pos.to_move;
        side[i] = g->side;
        opp[i] = g->opp;
        winner[i] = (int8_t)g->pos.winner;
    }
}
