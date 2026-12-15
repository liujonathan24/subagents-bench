/*
 * ORGANIZERS ONLY. Never put this file in the handout.
 *
 * The engine of the held-out Part b bots: the handout engine (engine.c) with
 * a stronger leaf value for its alpha-beta search. organizer/heldout.py
 * compiles it (connectk.core._compile) and plays it.
 *
 * The leaf value adds a threat term to the handout's line value. A threat is
 * an empty cell where a player's stone would complete a line. Under gravity,
 * a threat that cannot be played yet decides many endgames (Connect 4
 * theory): the first player wants threats on odd rows (1, 3, 5, ... from the
 * bottom), the second player on even rows, because the columns fill up in
 * turn and the opponent is eventually forced to play below the threat.
 *
 *   threat on the right row parity, lowest in its column      parity
 *   threat on the other parity, lowest in its column          off_parity
 *   threat above a lower threat of the opponent               blocked
 *   two threats of one player, one right above the other      + stacked
 *     (the opponent cannot block both: playing the lower one gives the upper)
 *
 * The move: the search finds the moves within `blend` of its best value;
 * among those, a one-move heuristic (a second set of bot parameters, as in
 * the handout's planner bot) picks. The search keeps the bot out of tactical
 * trouble; the heuristic plays the long game. blend = 0: the search alone.
 *
 * The held-out bots never use the handout's threat-space search or Monte
 * Carlo tree search (vcf, playouts): those are Part a bots, and heldout.py
 * refuses settings that turn them on.
 */
struct Pos;
struct Search;
static float strong_leaf(struct Search *s, const struct Pos *p);
#define LEAF_VALUE strong_leaf
#include "engine.c"

typedef struct {
    float parity, off_parity, blocked, stacked, blend;
} StrongParams;

static _Thread_local const StrongParams *strong_cfg = NULL;

static float strong_leaf(struct Search *s, const struct Pos *p) {
    int me = p->to_move;
    float v = leaf_value(s, p); /* the handout's line value */
    const StrongParams *q = strong_cfg;
    if (!q) return v;
    uint8_t t[2][NCELL];
    memset(t, 0, sizeof t);
    threat_cells(p, 1, t[0]);
    threat_cells(p, 2, t[1]);
    float score[2] = {0.0f, 0.0f};
    for (int col = 0; col < COLS; col++) {
        int lowest = 0; /* owner of the lowest threat in this column so far: 0 none, 1, 2, 3 both */
        for (int row = p->height[col] + 1; row < ROWS; row++) { /* the playable cell is the search's job */
            int c = row * COLS + col, here = 0;
            for (int who = 1; who <= 2; who++) {
                if (!t[who - 1][c]) continue;
                here |= who;
                int good = (row % 2 == 0) == (who == 1);
                float w = (lowest == 0 || lowest == who) ? (good ? q->parity : q->off_parity) : q->blocked;
                if (row + 1 < ROWS && t[who - 1][c + COLS]) w += q->stacked;
                score[who - 1] += w;
            }
            if (!lowest) lowest = here;
        }
    }
    return v + score[me - 1] - score[2 - me];
}

/* A held-out bot's column for one position: search parameters b, threat weights q, heuristic parameters h. */
EXPORT int32_t strong_bot_move(const int8_t *cells, int32_t to_move, int32_t last, const BotParams *b,
                               const StrongParams *q, const BotParams *h, uint64_t *rng) {
    static _Thread_local Search *s = NULL;
    if (!tables_ready) init_tables();
    if (!s) s = (Search *)calloc(1, sizeof(Search));
    Pos p;
    pos_from_cells(&p, cells, to_move, last);
    if (p.winner || !s) return -1;
    strong_cfg = q;
    int cand[COLS], m = q->blend > 0 ? search_root(s, &p, b, q->blend, NULL, cand) : 0;
    int col = m == 0 ? bot_move(s, &p, b, rng) : m == 1 ? cand[0] : heuristic_move(&p, h, cand, m, rng);
    strong_cfg = NULL;
    return col;
}
