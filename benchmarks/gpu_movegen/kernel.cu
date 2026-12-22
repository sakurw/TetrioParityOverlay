// Placement / T-spin generator, one thread per job (board, piece). Prepended by movegen.py: #define H (stored rows
// per board, 20 or 40) and the constexpr tables DX DY KN KX KY UP (same data as tables.py).
//
// Bitboards: one 64-bit word per column of a (rotation, x) pose plane. Bit b of column x+4 stands for y = 42 - b,
// so a soft drop moves one bit up and a drop fill is a carry of an integer addition.
// The reachable set is the closure of {left, right, down, CW, CCW, 180 (first legal test wins)} from (rot 0, 3, 20),
// i.e. exactly what a BFS visits; "reached by a rotation" and "reached by the upgrade kick" are derived from the
// finished closure, which is what FastReach accumulates over its BFS.
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
#define B0 42
#define NX 16                      // x + 4, x in -4..11; poses outside the board are never legal
#define XA 2                       // columns that can be legal: x = -2..8
#define XB 12
#define SLOTS 40
// error bits; a job with an error gets count 0 and nothing out of range is read or written
#define ERR_BOARD 1                // board index outside [0, nBoards)
#define ERR_ROWS 2                 // a row has bits above column 9
#define ERR_SLOTS 4                // more than SLOTS distinct T-spin placements
#define ERR_JOB 8                  // order[] holds something that is not a job (input or scratch changed during the call)
#define ERR_EMIT 16                // counts, offsets and slots disagree (scratch changed between the two kernels)
static constexpr u64 FIELD = ((1ull << 40) - 1) << 3;   // y = 39..0

__device__ __forceinline__ u64 yshift(u64 v, int dy) { return dy >= 0 ? v >> dy : v << -dy; }  // y -> y + dy
__device__ __forceinline__ u64 fill(u64 s, u64 l) { return s | (((l + s) ^ l) & l); }          // drop fill, s subset of l

__device__ constexpr int minDx(int p, int r) { int m = 9; for (int c = 0; c < 4; c++) if (DX[p][r][c] < m) m = DX[p][r][c]; return m; }
__device__ constexpr int maxDx(int p, int r) { int m = -9; for (int c = 0; c < 4; c++) if (DX[p][r][c] > m) m = DX[p][r][c]; return m; }
__device__ constexpr int minDy(int p, int r) { int m = 9; for (int c = 0; c < 4; c++) if (DY[p][r][c] < m) m = DY[p][r][c]; return m; }
__device__ constexpr int maxDy(int p, int r) { int m = -9; for (int c = 0; c < 4; c++) if (DY[p][r][c] > m) m = DY[p][r][c]; return m; }
__device__ constexpr int rowLo(int p, int r, int dy) { int m = 9; for (int c = 0; c < 4; c++) if (DY[p][r][c] == dy && DX[p][r][c] < m) m = DX[p][r][c]; return m; }
__device__ constexpr int rowHi(int p, int r, int dy) { int m = -9; for (int c = 0; c < 4; c++) if (DY[p][r][c] == dy && DX[p][r][c] > m) m = DX[p][r][c]; return m; }
template<int P> struct Info {
    static constexpr int orient = P == 3 ? 1 : (P == 0 || P == 4 || P == 6) ? 2 : 4;  // distinct cell sets
    static constexpr int states = P == 3 ? 1 : 4;
};

template<int P, int R> __device__ __forceinline__ void legalPlane(const u64* fre, u64 (*L)[NX])
{
    for (int x = XA; x <= XB; x++) {
        u64 v = ~0ull;
#pragma unroll
        for (int c = 0; c < 4; c++) v &= fre[x + DX[P][R][c]] << DY[P][R][c];
        L[R][x] = v;
    }
}

// rotation R -> (R + 1 + D') ; MODE 0: spread, 1: collect "rotated" and "upgrade" landings
template<int P, int R, int D, int MODE>
__device__ __forceinline__ u32 rotate(const u64 (*L)[NX], u64 (*S)[NX], u64 (*rot)[NX], u64 (*upg)[NX])
{
    constexpr int to = (R + D) & 3;
    constexpr int n = KN[P][R][D - 1];
    u64 fresh = 0;
    for (int x = XA; x <= XB; x++) {
        u64 rem = S[R][x];
        if (!rem) continue;
#pragma unroll
        for (int a = 0; a < n; a++) {
            const int ox = KX[P][R][D - 1][a], oy = KY[P][R][D - 1][a];
            const u64 hit = yshift(rem, oy) & L[to][x + ox];
            rem &= ~yshift(hit, -oy);
            if (MODE == 0) { fresh |= hit & ~S[to][x + ox]; S[to][x + ox] |= hit; }
            else { rot[to][x + ox] |= hit; if (a == 4 && UP[R][D - 1]) upg[to][x + ox] |= hit; }
        }
    }
    return fresh ? 1u << to : 0u;
}

template<int P, int R> __device__ __forceinline__ u32 spread(const u64 (*L)[NX], u64 (*S)[NX])
{
    u64 prev = 0, added = 0;
    for (int x = XA; x <= XB; x++) { prev = fill(S[R][x] | (prev & L[R][x]), L[R][x]); S[R][x] = prev; }
    prev = 0;
    for (int x = XB; x >= XA; x--) {
        const u64 old = S[R][x];
        prev = fill(old | (prev & L[R][x]), L[R][x]);
        added |= prev ^ old; S[R][x] = prev;
    }
    u32 dirty = added ? 1u << R : 0u;   // the way back added poses: this plane needs another pass
    if (Info<P>::states == 4) {
        dirty |= rotate<P, R, 1, 0>(L, S, 0, 0);
        dirty |= rotate<P, R, 3, 0>(L, S, 0, 0);
        dirty |= rotate<P, R, 2, 0>(L, S, 0, 0);
    }
    return dirty;
}

// after rows of a T at (r, x, y); returns lines cleared
__device__ int afterRows(const u16* b, int r, int x, int y, u16* out)
{
    int k = 0, full = 0;
    for (int row = 0; row < 40; row++) {
        u32 v = row < H ? b[row] : 0;
        for (int c = 0; c < 4; c++) if (y + DY[5][r][c] == row) v |= 1u << (x + DX[5][r][c]);
        if (v == 0x3FF) full++; else out[k++] = (u16)v;
    }
    while (k < 40) out[k++] = 0;
    return full;
}
__device__ bool sameAfter(const u16* b, u32 a, u32 c)
{
    u16 p[40], q[40];
    afterRows(b, a & 3, (int)(a >> 2 & 15) - 4, (int)(a >> 6 & 63) - 4, p);
    afterRows(b, c & 3, (int)(c >> 2 & 15) - 4, (int)(c >> 6 & 63) - 4, q);
    for (int i = 0; i < 40; i++) if (p[i] != q[i]) return false;
    return true;
}

// slots[s * nJobs + pos], pos = place of the job in the piece-sorted order (neighbour threads touch neighbour slots): non-T: lock mask of (orientation, leftmost column) (bits = y, see emit);
// T: one code per spin: r | x+4 << 2 | y+4 << 6 | maxY << 12 | lines << 18 | full << 24
template<int P> __device__ int countJob(const u16* b, u32* slots, int* count, long long nJobs, long long job, long long pos)
{
    u64 occ[NX];                    // occupied (outside of the field = 1), bit b = 42 - y
#pragma unroll
    for (int x = 0; x < NX; x++) occ[x] = 0;
    u32 any = 0;
    for (int y = 0; y < H; y++) {
        const u32 v = b[y];
        any |= v;
        if (!v) continue;
        const u64 bit = 1ull << (B0 - y);
#pragma unroll
        for (int x = 0; x < 10; x++) if (v >> x & 1) occ[x + 4] |= bit;
    }
    count[job] = 0;
    if (any > 0x3FF) return ERR_ROWS;
    u64 fre[NX];
#pragma unroll
    for (int x = 0; x < NX; x++) { fre[x] = x >= 4 && x < 14 ? FIELD & ~occ[x] : 0; occ[x] = ~fre[x]; }

    u64 L[4][NX], S[4][NX];
    for (int r = 0; r < 4; r++) for (int x = 0; x < NX; x++) { L[r][x] = 0; S[r][x] = 0; }
    legalPlane<P, 0>(fre, L);
    if (Info<P>::states == 4) { legalPlane<P, 1>(fre, L); legalPlane<P, 2>(fre, L); legalPlane<P, 3>(fre, L); }
    const u64 start = 1ull << (B0 - 20);
    if (!(L[0][3 + 4] & start)) return 0;
    S[0][3 + 4] = start;
    u32 dirty = 1;
    while (dirty) {
        if (dirty & 1) dirty = (dirty & ~1u) | spread<P, 0>(L, S);
        if (Info<P>::states == 4) {
            if (dirty & 2) dirty = (dirty & ~2u) | spread<P, 1>(L, S);
            if (dirty & 4) dirty = (dirty & ~4u) | spread<P, 2>(L, S);
            if (dirty & 8) dirty = (dirty & ~8u) | spread<P, 3>(L, S);
        }
    }

    // rows complete without the columns lo..hi: pre[lo] & suf[hi + 1]
    u64 pre[11], suf[11];
    pre[0] = FIELD; suf[10] = FIELD;
#pragma unroll
    for (int c = 0; c < 10; c++) pre[c + 1] = pre[c] & occ[c + 4];
#pragma unroll
    for (int c = 9; c >= 0; c--) suf[c] = suf[c + 1] & occ[c + 4];
    const bool hadFull = pre[10] != 0;
    int n = 0;

    if (P != 5) {
        if (hadFull) return 0;      // every placement "clears a line"
        u64 lock[4][10];
        for (int r = 0; r < 4; r++) for (int c = 0; c < 10; c++) lock[r][c] = 0;
#pragma unroll
        for (int r = 0; r < Info<P>::states; r++) {
            const int o = r % Info<P>::orient;        // same cell set as rotation o, shifted
            for (int c = 0; c + maxDx(P, r) - minDx(P, r) < 10; c++) {
                const int x = c - minDx(P, r) + 4;
                lock[o][c] |= yshift(S[r][x] & ~(L[r][x] >> 1), minDy(P, r) - minDy(P, o));
            }
        }
#pragma unroll
        for (int r = 0; r < Info<P>::orient; r++)
            for (int c = 0; c < 10; c++) {
                u64 m = lock[r][c];
                if (m) {
                    m &= ~0ull << (B0 - 19 + maxDy(P, r));      // y + maxDy <= 19
#pragma unroll
                    for (int dy = minDy(P, r); dy <= maxDy(P, r); dy++)
                        m &= ~((pre[c + rowLo(P, r, dy) - minDx(P, r)] & suf[c + rowHi(P, r, dy) - minDx(P, r) + 1]) << dy);
                }
                const u32 w = (u32)(m >> 20);         // y = 22..-2 -> bits 0..24
                n += __popc(w);
                slots[(long long)(r * 10 + c) * nJobs + pos] = w;
            }
        count[job] = n;
        return 0;
    }

    u64 rot[4][NX], upg[4][NX];
    for (int r = 0; r < 4; r++) for (int x = 0; x < NX; x++) { rot[r][x] = 0; upg[r][x] = 0; }
    rotate<5, 0, 1, 1>(L, S, rot, upg); rotate<5, 0, 2, 1>(L, S, rot, upg); rotate<5, 0, 3, 1>(L, S, rot, upg);
    rotate<5, 1, 1, 1>(L, S, rot, upg); rotate<5, 1, 2, 1>(L, S, rot, upg); rotate<5, 1, 3, 1>(L, S, rot, upg);
    rotate<5, 2, 1, 1>(L, S, rot, upg); rotate<5, 2, 2, 1>(L, S, rot, upg); rotate<5, 2, 3, 1>(L, S, rot, upg);
    rotate<5, 3, 1, 1>(L, S, rot, upg); rotate<5, 3, 2, 1>(L, S, rot, upg); rotate<5, 3, 3, 1>(L, S, rot, upg);
    bool over = false;
#pragma unroll
    for (int r = 0; r < 4; r++)
        for (int c = 0; c + maxDx(5, r) - minDx(5, r) < 10; c++) {
            const int x = c - minDx(5, r) + 4;
            u64 m = rot[r][x] & ~(L[r][x] >> 1) & (~0ull << (B0 - 19 + maxDy(5, r)));
            if (!m) continue;
            u64 clr = hadFull ? ~0ull : 0;
#pragma unroll
            for (int dy = minDy(5, r); dy <= maxDy(5, r); dy++)
                clr |= (pre[c + rowLo(5, r, dy) - minDx(5, r)] & suf[c + rowHi(5, r, dy) - minDx(5, r) + 1]) << dy;
            m &= clr;
            if (!m) continue;
            // corners of the box: bl, br at dy 0 and tl, tr at dy 2
            const u64 bl = occ[x], br = occ[x + 2];
            const u64 tl = (occ[x] << 2) | 3, tr = (occ[x + 2] << 2) | 3;
            const u64 three = (bl & br & (tl | tr)) | (tl & tr & (bl | br));
            const u64 front = r == 0 ? tl & tr : r == 1 ? tr & br : r == 2 ? bl & br : tl & bl;
            const u64 still = ~L[r][x - 1] & ~L[r][x + 1] & ~(L[r][x] << 1);
            const u64 fullSpin = three & (front | upg[r][x]);
            m &= three | still;
            while (m) {
                const int bit = __ffsll((long long)m) - 1;
                m &= m - 1;
                const int y = B0 - bit;
                u16 tmp[40];
                const int lines = afterRows(b, r, x - 4, y, tmp);
                const u32 code = r | x << 2 | (u32)(y + 4) << 6 | (u32)(y + maxDy(5, r)) << 12
                    | (u32)lines << 18 | (u32)(fullSpin >> bit & 1) << 24;
                bool dup = false;                     // same (after rows, maxY, kind): keep one
                for (int j = 0; j < n && !dup; j++) {
                    const u32 o = slots[(long long)j * nJobs + pos];
                    if ((o >> 12) == (code >> 12)) dup = sameAfter(b, o, code);
                }
                if (dup) continue;
                if (n == SLOTS) { over = true; break; }
                slots[(long long)n * nJobs + pos] = code;
                n++;
            }
        }
    if (over) return ERR_SLOTS;
    count[job] = n;
    return 0;
}

// writes children [at, at + n) only; returns false if the slots hold a different number of children
template<int P> __device__ bool emitJob(const u16* b, const u32* slots, long long nJobs, long long job, long long pos, int n, long long at,
                                        int* owner, u16* rows, u8* kind, signed char* maxy, u8* lines, u16* pose)
{
    u64 base[H / 4];
    if (rows) for (int w = 0; w < H / 4; w++) base[w] = ((const u64*)b)[w];
    if (P == 5) {
        if (n > SLOTS) return false;
        for (int j = 0; j < n; j++, at++) {
            const u32 c = slots[(long long)j * nJobs + pos];
            const int ln = c >> 18 & 63;
            owner[at] = (int)job; maxy[at] = c >> 12 & 63; lines[at] = ln; pose[at] = c & 0xFFF;
            kind[at] = c >> 24 & 1 ? 1 + (ln < 3 ? ln : 3) : 1;
            if (rows) {
                u16 tmp[40];
                afterRows(b, c & 3, (int)(c >> 2 & 15) - 4, (int)(c >> 6 & 63) - 4, tmp);
                for (int y = 0; y < H; y++) rows[at * H + y] = tmp[y];
            }
        }
        return true;
    }
    int left = n;
#pragma unroll
    for (int r = 0; r < Info<P>::orient; r++)
        for (int c = 0; c < 10; c++) {
            // only bits of poses inside of rows 0..19 (always true for what countJob stored)
            u32 m = slots[(long long)(r * 10 + c) * nJobs + pos] & (((2u << (22 + minDy(P, r))) - 1) & (~0u << (3 + maxDy(P, r))));
            if (c + maxDx(P, r) - minDx(P, r) > 9) m = 0;
            const int x = c - minDx(P, r);
            left -= __popc(m);
            if (left < 0) return false;
            while (m) {
                const int y = B0 - 20 - (__ffs(m) - 1);
                m &= m - 1;
                owner[at] = (int)job; kind[at] = 0; lines[at] = 0; maxy[at] = y + maxDy(P, r);
                pose[at] = r | (x + 4) << 2 | (y + 4) << 6;
                if (rows) {
                    u64* o = (u64*)(rows + at * H);
                    u64 add[5] = {0, 0, 0, 0, 0};     // placed cells are at y <= 19
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const int cy = y + DY[P][r][k];
                        add[cy >> 2] |= 1ull << ((cy & 3) * 16 + x + DX[P][r][k]);
                    }
#pragma unroll
                    for (int w = 0; w < H / 4; w++) o[w] = w < 5 ? base[w] | add[w] : base[w];
                }
                at++;
            }
        }
    return left == 0;
}

// order[first + i] = job processed by thread i (jobs of one piece per launch); board[job] = row index (null = job)
template<int P> __global__ void countK(const u16* rows, long long nBoards, const int* board, const long long* order, long long first,
                                       int nThreads, long long nJobs, u32* slots, int* count, int* error)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nThreads) return;
    const long long job = order[first + i];
    if (job < 0 || job >= nJobs) { atomicOr(error, ERR_JOB); return; }
    const long long k = board ? (long long)board[job] : job;
    if (k < 0 || k >= nBoards) { count[job] = 0; atomicOr(error, ERR_BOARD); return; }
    const int e = countJob<P>(rows + k * H, slots, count, nJobs, job, first + i);
    if (e) atomicOr(error, e);
}
template<int P> __global__ void emitK(const u16* rows, long long nBoards, const int* board, const long long* order, long long first,
                                      int nThreads, long long nJobs, const u32* slots, const int* count, const long long* offset,
                                      long long total, int* error,
                                      int* owner, u16* out, u8* kind, signed char* maxy, u8* lines, u16* pose)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nThreads) return;
    const long long job = order[first + i];
    if (job < 0 || job >= nJobs) { atomicOr(error, ERR_JOB); return; }
    const int n = count[job];
    if (!n) return;
    const long long k = board ? (long long)board[job] : job, at = offset[job];
    if (k < 0 || k >= nBoards || n < 0 || at < 0 || at + n > total
        || !emitJob<P>(rows + k * H, slots, nJobs, job, first + i, n, at, owner, out, kind, maxy, lines, pose)) atomicOr(error, ERR_EMIT);
}
