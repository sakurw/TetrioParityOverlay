// Kernels of the M6 training loop (m6_fast.py). Appended to gpu_movegen/kernel.cu (H = 20), whose move rules are reused.
// Every kernel replaces a chain of small torch calls and never needs a host sync.
#define MAXSUB 48
#define BW 11                       // words of a stored board: 10 columns (bit k = y 19 - k) + hold

// ------------------------------------------------ boards as columns ------------------------------------------------
__device__ __forceinline__ void toCols(const u16* b, u32* col)
{
#pragma unroll
    for (int x = 0; x < 10; x++) col[x] = 0;
    for (int y = 0; y < 20; y++) {
        const u32 v = b[y];
#pragma unroll
        for (int x = 0; x < 10; x++) col[x] |= (v >> x & 1) << (19 - y);
    }
}

struct Field { u64 fre[NX], occ[NX]; };
__device__ __forceinline__ void toField(const u32* col, Field& f)
{
#pragma unroll
    for (int x = 0; x < NX; x++) {
        f.fre[x] = x >= 4 && x < 14 ? FIELD & ~((u64)col[x - 4] << (B0 - 19)) : 0;
        f.occ[x] = ~f.fre[x];
    }
}

template<int P> __device__ __forceinline__ void reach(const u64 (*L)[NX], u64 (*S)[NX])
{
    u32 dirty = 1;
    while (dirty) {
        if (dirty & 1) dirty = (dirty & ~1u) | spread<P, 0>(L, S);
        if (Info<P>::states == 4) {
            if (dirty & 2) dirty = (dirty & ~2u) | spread<P, 1>(L, S);
            if (dirty & 4) dirty = (dirty & ~4u) | spread<P, 2>(L, S);
            if (dirty & 8) dirty = (dirty & ~8u) | spread<P, 3>(L, S);
        }
    }
}

__device__ __forceinline__ void fullRows(const u64* occ, u64* pre, u64* suf)
{
    pre[0] = FIELD; suf[10] = FIELD;
#pragma unroll
    for (int c = 0; c < 10; c++) pre[c + 1] = pre[c] & occ[c + 4];
#pragma unroll
    for (int c = 9; c >= 0; c--) suf[c] = suf[c + 1] & occ[c + 4];
}

// Does countJob<5> find at least one T-spin? The conditions that need no reachability (rests, clears a line, three
// corners or immobile) are tested first; most boards fail them and never pay for the flood fill.
template<int R> __device__ __forceinline__ u64 legalAt(const u64* fre, int x)
{
    u64 v = ~0ull;
#pragma unroll
    for (int c = 0; c < 4; c++) v &= fre[x + DX[5][R][c]] << DY[5][R][c];
    return v;
}
template<int R> __device__ __forceinline__ u64 candidates(const Field& f, const u64* pre, const u64* suf, u64* out)
{
    u64 any = 0, left = 0, here = legalAt<R>(f.fre, 4 - minDx(5, R));
#pragma unroll
    for (int c = 0; c + maxDx(5, R) - minDx(5, R) < 10; c++) {
        const int x = c - minDx(5, R) + 4;
        const u64 right = c + 1 + maxDx(5, R) - minDx(5, R) < 10 ? legalAt<R>(f.fre, x + 1) : 0;
        u64 clr = pre[10] ? ~0ull : 0;
#pragma unroll
        for (int dy = minDy(5, R); dy <= maxDy(5, R); dy++)
            clr |= (pre[c + rowLo(5, R, dy) - minDx(5, R)] & suf[c + rowHi(5, R, dy) - minDx(5, R) + 1]) << dy;
        const u64 bl = f.occ[x], br = f.occ[x + 2], tl = (bl << 2) | 3, tr = (br << 2) | 3;
        const u64 three = (bl & br & (tl | tr)) | (tl & tr & (bl | br));
        const u64 still = ~left & ~right & ~(here << 1);
        const u64 m = here & ~(here >> 1) & (~0ull << (B0 - 19 + maxDy(5, R))) & clr & (three | still);
        if (out) out[x] = m;
        any |= m;
        left = here; here = right;
    }
    return any;
}
// poses of rotation R whose rotation by D ends in a candidate (the kick test that applies depends on L only)
template<int R, int D> __device__ __forceinline__ u64 sources(const u64 (*L)[NX], const u64 (*cand)[NX], u64 (*Q)[NX])
{
    constexpr int to = (R + D) & 3, n = KN[5][R][D - 1];
    u64 any = 0;
    for (int x = XA; x <= XB; x++) {
        u64 rem = L[R][x], got = 0;
        if (!rem) continue;
#pragma unroll
        for (int a = 0; a < n; a++) {
            const int ox = KX[5][R][D - 1][a], oy = KY[5][R][D - 1][a];
            const u64 hit = yshift(rem, oy) & L[to][x + ox];
            rem &= ~yshift(hit, -oy);
            got |= yshift(hit & cand[to][x + ox], -oy);
        }
        Q[R][x] |= got; any |= got;
    }
    return any;
}
__device__ __forceinline__ bool meets(const u64 (*S)[NX], const u64 (*Q)[NX])
{
    u64 any = 0;
    for (int r = 0; r < 4; r++) for (int x = XA; x <= XB; x++) any |= S[r][x] & Q[r][x];
    return any != 0;
}
// is some candidate the end of a rotation from a reachable pose? stops at the first one
__device__ __noinline__ bool tReachable(const Field& f, const u64* pre, const u64* suf)
{
    u64 L[4][NX], S[4][NX], cand[4][NX];
    u64 Q[4][NX];
    for (int r = 0; r < 4; r++) for (int x = 0; x < NX; x++) { L[r][x] = 0; S[r][x] = 0; Q[r][x] = 0; cand[r][x] = 0; }
    candidates<0>(f, pre, suf, cand[0]); candidates<1>(f, pre, suf, cand[1]); candidates<2>(f, pre, suf, cand[2]); candidates<3>(f, pre, suf, cand[3]);
    legalPlane<5, 0>(f.fre, L); legalPlane<5, 1>(f.fre, L); legalPlane<5, 2>(f.fre, L); legalPlane<5, 3>(f.fre, L);
    const u64 start = 1ull << (B0 - 20);
    if (!(L[0][3 + 4] & start)) return false;
    u64 any = sources<0, 1>(L, cand, Q) | sources<0, 2>(L, cand, Q) | sources<0, 3>(L, cand, Q);
    any |= sources<1, 1>(L, cand, Q) | sources<1, 2>(L, cand, Q) | sources<1, 3>(L, cand, Q);
    any |= sources<2, 1>(L, cand, Q) | sources<2, 2>(L, cand, Q) | sources<2, 3>(L, cand, Q);
    any |= sources<3, 1>(L, cand, Q) | sources<3, 2>(L, cand, Q) | sources<3, 3>(L, cand, Q);
    if (!any) return false;
    S[0][3 + 4] = start;
    u32 dirty = 1;
    while (dirty) {
        if (dirty & 1) dirty = (dirty & ~1u) | spread<5, 0>(L, S);
        if (dirty & 2) dirty = (dirty & ~2u) | spread<5, 1>(L, S);
        if (dirty & 4) dirty = (dirty & ~4u) | spread<5, 2>(L, S);
        if (dirty & 8) dirty = (dirty & ~8u) | spread<5, 3>(L, S);
        if (meets(S, Q)) return true;
    }
    return false;
}
__device__ __forceinline__ bool tExists(const u32* col)
{
    Field f;
    toField(col, f);
    u64 pre[11], suf[11];
    fullRows(f.occ, pre, suf);
    if (!(candidates<0>(f, pre, suf, 0) | candidates<1>(f, pre, suf, 0) | candidates<2>(f, pre, suf, 0) | candidates<3>(f, pre, suf, 0))) return false;
    return tReachable(f, pre, suf);
}

// lock masks of a non-T piece, same words and order as countJob; returns the number of placements
template<int P> __device__ __noinline__ int locksP(const u32* col, u32* w)
{
    Field f;
    toField(col, f);
    u64 pre[11], suf[11], L[4][NX], S[4][NX];
    fullRows(f.occ, pre, suf);
#pragma unroll
    for (int k = 0; k < 40; k++) w[k] = 0;
    if (pre[10]) return 0;
    for (int r = 0; r < 4; r++) for (int x = 0; x < NX; x++) { L[r][x] = 0; S[r][x] = 0; }
    legalPlane<P, 0>(f.fre, L);
    if (Info<P>::states == 4) { legalPlane<P, 1>(f.fre, L); legalPlane<P, 2>(f.fre, L); legalPlane<P, 3>(f.fre, L); }
    const u64 start = 1ull << (B0 - 20);
    if (!(L[0][3 + 4] & start)) return 0;
    S[0][3 + 4] = start;
    reach<P>(L, S);
    u64 lock[4][10];
    for (int r = 0; r < 4; r++) for (int c = 0; c < 10; c++) lock[r][c] = 0;
#pragma unroll
    for (int r = 0; r < Info<P>::states; r++) {
        const int o = r % Info<P>::orient;
        for (int c = 0; c + maxDx(P, r) - minDx(P, r) < 10; c++) {
            const int x = c - minDx(P, r) + 4;
            lock[o][c] |= yshift(S[r][x] & ~(L[r][x] >> 1), minDy(P, r) - minDy(P, o));
        }
    }
    int n = 0;
#pragma unroll
    for (int r = 0; r < Info<P>::orient; r++)
        for (int c = 0; c < 10; c++) {
            u64 m = lock[r][c];
            if (!m) continue;
            m &= ~0ull << (B0 - 19 + maxDy(P, r));
#pragma unroll
            for (int dy = minDy(P, r); dy <= maxDy(P, r); dy++)
                m &= ~((pre[c + rowLo(P, r, dy) - minDx(P, r)] & suf[c + rowHi(P, r, dy) - minDx(P, r) + 1]) << dy);
            w[r * 10 + c] = (u32)(m >> 20);
            n += __popc(w[r * 10 + c]);
        }
    return n;
}
__device__ __forceinline__ int locks(int p, const u32* col, u32* w)
{
    switch (p) {
        case 0: return locksP<0>(col, w);
        case 1: return locksP<1>(col, w);
        case 2: return locksP<2>(col, w);
        case 3: return locksP<3>(col, w);
        case 4: return locksP<4>(col, w);
        case 6: return locksP<6>(col, w);
    }
#pragma unroll
    for (int k = 0; k < 40; k++) w[k] = 0;
    return 0;                       // T: the look-ahead never holds a board with a T slot, so a T has no move there
}
// cells of one placement (r, leftmost column c, bit) as column bits
static __device__ constexpr int MINDX[7][4] = {
    {minDx(0,0), minDx(0,1), minDx(0,2), minDx(0,3)}, {minDx(1,0), minDx(1,1), minDx(1,2), minDx(1,3)},
    {minDx(2,0), minDx(2,1), minDx(2,2), minDx(2,3)}, {minDx(3,0), minDx(3,1), minDx(3,2), minDx(3,3)},
    {minDx(4,0), minDx(4,1), minDx(4,2), minDx(4,3)}, {minDx(5,0), minDx(5,1), minDx(5,2), minDx(5,3)},
    {minDx(6,0), minDx(6,1), minDx(6,2), minDx(6,3)}};
__device__ __forceinline__ void putPiece(int p, int k, int bit, const u32* col, u32* out)
{
    const int r = k / 10, x = k % 10 - MINDX[p][r], y = B0 - 20 - bit;
#pragma unroll
    for (int i = 0; i < 10; i++) out[i] = col[i];
#pragma unroll
    for (int i = 0; i < 4; i++) out[x + DX[p][r][i]] |= 1u << (19 - (y + DY[p][r][i]));
}

// ------------------------------------------------ move features ------------------------------------------------
__device__ __forceinline__ u16 bf(float v) { return (u16)(__float_as_uint(v) >> 16); }     // exact values only

// t_feat and the direct part of look_feat; states that need the look-ahead go to crit[]. width 24 or 51.
__global__ void tfeatK(const u16* rows, const u8* hold, const u8* q, int n, int width, u32* slots, u16* out, int* crit, int* nCrit, int* error)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u16* b = rows + (long long)i * 20;
    u32 col[10];
    toCols(b, col);
    int cnt = 0, k[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (tExists(col)) {
        const int e = countJob<5>(b, slots, &cnt, n, 0, i);
        if (e) { atomicOr(error, e); cnt = 0; }
        for (int j = 0; j < cnt; j++) {
            const u32 c = slots[(long long)j * n + i];
            const int ln = c >> 18 & 63;
            k[c >> 24 & 1 ? (ln < 3 ? ln : 3) : 0]++;
            k[4 + (c >> 12 & 63) / 5]++;
        }
    }
    u16* o = out + (long long)i * width;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        o[j] = bf(k[j] >= 1 ? 1.f : 0.f); o[8 + j] = bf(k[j] >= 2 ? 1.f : 0.f); o[16 + j] = bf((k[j] < 8 ? k[j] : 8) * 0.25f);
    }
    if (width == 24) return;
    o += 24;
#pragma unroll
    for (int j = 0; j < 27; j++) o[j] = 0;
    const u8* p = q + (long long)i * 5;
    int seen = (hold[i] & 7) == 5, d = 6;
    for (int j = 0; j < 5; j++) { seen += p[j] == 5; if (seen >= 2) { d = j + 1; break; } }
    const bool now = cnt > 0;
    o[d - 1] = bf(1.f);
    o[5 + d] = bf(now ? 0.f : 1.f);
    if (d >= 2 && d <= 4 && !now) crit[atomicAdd(nCrit, 1)] = i;
}

// Look-ahead, breadth first over a chunk of critical states ("roots"), so that all threads of a kernel do the same work:
//   lookLocksK  boards of the level -> placements: number per source and one code per child (item | type | word | bit)
//   lookRestK, lookReachK   children -> hits per root (children with a T slot)
//   lookNextK   roots -> feature value; roots without a hit choose at most `sub` children as the boards of the next level
// Board b of root r is item r * MAXSUB + b. Sources of a root in order: placements of all boards, swaps of all boards, stores.
struct Pool {                       // one allocation, see m6_fast.look_kernels
    int* root;                      // [R] state index
    int* nb;                        // [R] boards of this level
    int* first;                     // [R]
    int* hits;                      // [R]
    u16* num;                       // [R * 3 * MAXSUB] children per source
    u32* board;                     // [2 levels][R * MAXSUB][BW]
    u32* pick;                      // [R * MAXSUB] source << 8 | index of the child within the source
};
__device__ __forceinline__ Pool pool(u32* mem, int R)
{
    Pool p;
    p.root = (int*)mem; p.nb = p.root + R; p.first = p.nb + R; p.hits = p.first + R;
    p.num = (u16*)(p.hits + R);
    p.pick = (u32*)(p.num + (long long)R * 3 * MAXSUB);
    p.board = p.pick + (long long)R * MAXSUB;
    return p;
}
__device__ __forceinline__ int secondT(int h, const u8* q)
{
    int seen = (h & 7) == 5;
    for (int j = 0; j < 5; j++) { seen += q[j] == 5; if (seen >= 2) return j + 1; }
    return 6;
}
__device__ __forceinline__ int sourcePiece(int type, int cur, int h)          // -1: no such move, 8: store
{
    if (type == 0) return cur;
    if (type == 1) return h < 7 && h != cur ? h : -1;
    return h == 7 ? 8 : -1;
}
__device__ __forceinline__ void nth(int n, const u32* w, int& g, int& bit)
{
    g = 0;
    while (n >= __popc(w[g])) n -= __popc(w[g++]);
    u32 v = w[g];
    while (n--) v &= v - 1;
    bit = __ffs(v) - 1;
}

__global__ void lookStartK(const u16* rows, const u8* hold, const int* crit, int R, u32* mem)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const Pool p = pool(mem, R);
    const int i = crit[r];
    u32 col[10];
    toCols(rows + (long long)i * 20, col);
    p.root[r] = i; p.nb[r] = 1; p.first[r] = 3; p.hits[r] = 0;
    u32* o = p.board + (long long)r * MAXSUB * BW;
#pragma unroll
    for (int x = 0; x < 10; x++) o[x] = col[x];
    o[10] = hold[i];
}

// one thread per (root, board, type 0 / 1); level 0 has one board per root
__global__ void lookLocksK(const u8* q, int R, int k, u32* mem, u32* child, int cap, int* nChild, int* error)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x, per = k ? MAXSUB : 1;
    if (t >= R * per * 2) return;
    const int type = t & 1, b = (t >> 1) % per, r = (t >> 1) / per;
    const Pool p = pool(mem, R);
    if (b >= p.nb[r]) return;
    const int cur = q[(long long)p.root[r] * 5 + k], item = r * MAXSUB + b;
    const u32* o = p.board + ((long long)(k & 1) * R * MAXSUB + item) * BW;
    const int h = o[10], pc = sourcePiece(type, cur, h);
    u32 col[10], w[40];
#pragma unroll
    for (int x = 0; x < 10; x++) col[x] = o[x];
    const int m = pc < 0 ? 0 : locks(pc, col, w);
    p.num[(r * 3 + type) * MAXSUB + b] = m;
    if (!type) p.num[(r * 3 + 2) * MAXSUB + b] = h == 7;
    if (!m) return;
    int at = atomicAdd(nChild, m);
    if (at + m > cap) { atomicOr(error, 32); return; }
    for (int g = 0; g < 40; g++) for (u32 v = w[g]; v; v &= v - 1) child[at++] = (u32)item << 12 | type << 11 | g << 5 | (__ffs(v) - 1);
}

__device__ __forceinline__ int loadChild(const Pool& p, const u8* q, int R, int k, u32 c, u32* ch)       // returns the root
{
    const int item = c >> 12, r = item / MAXSUB;
    const u32* o = p.board + ((long long)(k & 1) * R * MAXSUB + item) * BW;
    u32 col[10];
#pragma unroll
    for (int x = 0; x < 10; x++) col[x] = o[x];
    putPiece(c >> 11 & 1 ? (int)o[10] : q[(long long)p.root[r] * 5 + k], c >> 5 & 63, c & 31, col, ch);
    return r;
}
// children that may have a T slot (no reachability yet) are collected, so that the flood fill below runs on full warps
__global__ void lookRestK(const u8* q, int R, int k, u32* mem, const u32* child, int cap, const int* nChild, int* next, u32* some, int* nSome, int workers)
{
    if ((int)(blockIdx.x * blockDim.x + threadIdx.x) >= workers) return;
    const Pool p = pool(mem, R);
    const int total = *nChild < cap ? *nChild : cap;
    for (;;) {
        const int at = atomicAdd(next, 1);
        if (at >= total) return;
        u32 ch[10];
        loadChild(p, q, R, k, child[at], ch);
        Field f;
        toField(ch, f);
        u64 pre[11], suf[11];
        fullRows(f.occ, pre, suf);
        if (candidates<0>(f, pre, suf, 0) | candidates<1>(f, pre, suf, 0) | candidates<2>(f, pre, suf, 0) | candidates<3>(f, pre, suf, 0))
            some[atomicAdd(nSome, 1)] = child[at];
    }
}
__global__ void lookReachK(const u8* q, int R, int k, u32* mem, const u32* some, const int* nSome, int* next, int workers)
{
    if ((int)(blockIdx.x * blockDim.x + threadIdx.x) >= workers) return;
    const Pool p = pool(mem, R);
    for (;;) {
        const int at = atomicAdd(next, 1);
        if (at >= *nSome) return;
        u32 ch[10];
        const int r = loadChild(p, q, R, k, some[at], ch);
        Field f;
        toField(ch, f);
        u64 pre[11], suf[11];
        fullRows(f.occ, pre, suf);
        if (tReachable(f, pre, suf)) atomicAdd(p.hits + r, 1);
    }
}

__global__ void lookNextK(const u8* q, const u8* hold, int width, int sub, const u16* logTab, int logN, int R, int k, u32* mem, u16* out)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const Pool p = pool(mem, R);
    const int nb = p.nb[r], i = p.root[r], d = secondT(hold[i], q + (long long)i * 5), hits = p.hits[r];
    u16* o = out + (long long)i * width + 24;
    p.nb[r] = 0;
    if (nb) {
        o[24 + k] = logTab[hits < logN ? hits : logN - 1];
        if (hits) p.first[r] = k;
        else if (k + 2 < d) {
            const u16* num = p.num + (long long)r * 3 * MAXSUB;
            int c = 0;
            for (int a = 0; a < 3; a++) for (int b = 0; b < nb; b++) c += num[a * MAXSUB + b];
            // evenly spaced: child j with floor(j sub / c) != floor((j - 1) sub / c)
            int j = 0, kept = 0;
            for (int a = 0; a < 3; a++) for (int b = 0; b < nb; b++) {
                const int m = num[a * MAXSUB + b];
                for (int x = 0; x < m; x++, j++)
                    if (c <= sub || !j || (j * sub) / c != ((j - 1) * sub) / c) p.pick[r * MAXSUB + kept++] = (a * MAXSUB + b) << 8 | x;
            }
            p.nb[r] = kept;
        }
    }
    p.hits[r] = 0;
    if (k == 2 || k + 2 >= d) o[12 + (d - 2) * 4 + p.first[r]] = bf(1.f);
    // (a root that stops early keeps its `first`; the flag is written once, by the last level of its deadline)
}

// boards of level k + 1 from the picks
__global__ void lookMoveK(const u8* q, int R, int k, u32* mem)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= R * MAXSUB) return;
    const int r = t / MAXSUB, b = t % MAXSUB;
    const Pool p = pool(mem, R);
    if (b >= p.nb[r]) return;
    const int src = p.pick[t] >> 8, x = p.pick[t] & 255, type = src / MAXSUB, cur = q[(long long)p.root[r] * 5 + k];
    const u32* o = p.board + ((long long)(k & 1) * R * MAXSUB + r * MAXSUB + src % MAXSUB) * BW;
    u32* n = p.board + ((long long)(~k & 1) * R * MAXSUB + t) * BW;
    const int h = o[10];
    u32 col[10], ch[10], w[40];
#pragma unroll
    for (int y = 0; y < 10; y++) ch[y] = col[y] = o[y];
    if (type < 2) {
        const int pc = type ? h : cur;
        int g, bit;
        locks(pc, col, w);
        nth(x, w, g, bit);
        putPiece(pc, g, bit, col, ch);
    }
#pragma unroll
    for (int y = 0; y < 10; y++) n[y] = ch[y];
    n[10] = type == 0 ? (h > 7 ? h - 8 : h) : type == 1 ? cur : cur + 8;
}

// ------------------------------------------------ children in owner order ------------------------------------------------
__device__ int countAny(int p, const u16* b, u32* slots, int* count, long long nJobs, long long pos)
{
    switch (p) {
        case 0: return countJob<0>(b, slots, count, nJobs, 0, pos);
        case 1: return countJob<1>(b, slots, count, nJobs, 0, pos);
        case 2: return countJob<2>(b, slots, count, nJobs, 0, pos);
        case 3: return countJob<3>(b, slots, count, nJobs, 0, pos);
        case 4: return countJob<4>(b, slots, count, nJobs, 0, pos);
        case 5: return countJob<5>(b, slots, count, nJobs, 0, pos);
        case 6: return countJob<6>(b, slots, count, nJobs, 0, pos);
    }
    return ERR_JOB;
}
__device__ bool emitAny(int p, const u16* b, const u32* slots, long long nJobs, long long pos, int n, long long at,
                        int* owner, u16* rows, u8* kind, signed char* maxy, u8* lines, u16* pose)
{
    switch (p) {
        case 0: return emitJob<0>(b, slots, nJobs, 0, pos, n, at, owner, rows, kind, maxy, lines, pose);
        case 1: return emitJob<1>(b, slots, nJobs, 0, pos, n, at, owner, rows, kind, maxy, lines, pose);
        case 2: return emitJob<2>(b, slots, nJobs, 0, pos, n, at, owner, rows, kind, maxy, lines, pose);
        case 3: return emitJob<3>(b, slots, nJobs, 0, pos, n, at, owner, rows, kind, maxy, lines, pose);
        case 4: return emitJob<4>(b, slots, nJobs, 0, pos, n, at, owner, rows, kind, maxy, lines, pose);
        case 5: return emitJob<5>(b, slots, nJobs, 0, pos, n, at, owner, rows, kind, maxy, lines, pose);
        case 6: return emitJob<6>(b, slots, nJobs, 0, pos, n, at, owner, rows, kind, maxy, lines, pose);
    }
    return false;
}
// one thread per (state, place / swap / store); num[3 i + type]
__global__ void childCountK(const u16* rows, const u8* hold, const u8* cur, int n, u32* slots, int* num, int* error)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 3 * n) return;
    const int i = t % n, type = t / n, pc = sourcePiece(type, cur[i], hold[i]);
    int c = 0;
    if (type == 2) c = pc == 8;
    else if (pc >= 0) {
        const int e = countAny(pc, rows + (long long)i * 20, slots, &c, 2ll * n, t);
        if (e) { atomicOr(error, e); c = 0; }
    }
    num[i * 3 + type] = c;
}
// at = exclusive prefix sum of num
__global__ void childEmitK(const u16* rows, const u8* hold, const u8* cur, int n, const u32* slots, const int* num, const long long* at,
                           int* owner, u16* out, u8* kind, signed char* maxy, u8* lines, u16* pose, u8* newHold, int* error)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 3 * n) return;
    const int i = t % n, type = t / n, m = num[i * 3 + type], h = hold[i];
    const long long a = at[i * 3 + type];
    if (!m) return;
    if (type == 2) {
        for (int y = 0; y < 20; y++) out[a * 20 + y] = rows[(long long)i * 20 + y];
        kind[a] = 0; lines[a] = 0; owner[a] = i; newHold[a] = cur[i] + 8;
        return;
    }
    if (!emitAny(type ? h : cur[i], rows + (long long)i * 20, slots, 2ll * n, t, m, a, owner, out, kind, maxy, lines, pose)) atomicOr(error, ERR_EMIT);
    for (int j = 0; j < m; j++) { owner[a + j] = i; newHold[a + j] = type ? cur[i] : h > 7 ? h - 8 : h; }
}

// ------------------------------------------------ dense net input ------------------------------------------------
// m6_common.board_feat, then a gap of `gap` values (row embeddings), then the move features. Values come from tables made
// by torch (h / 20, difference / 10, bag set), so the bfloat16 rounding is torch's. idx: rows to take (null = all);
// g is per owner (null owner = per row). twin = C: index C + i is child i with a T as the last revealed piece. emb: the 30 embedding indices of the "row" net.
__global__ void inputK(const u16* rows, const u8* hold, const u8* g, const int* owner, const u16* mf, int nmf, const int* idx, int n, int gap,
                       const u16* H20, const u16* D10, const u16* BAG, int twin, const u8* q, u16* out, int* emb)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int i = idx ? idx[t] : t;
    const bool second = twin && i >= twin;
    if (second) i -= twin;
    const u16* b = rows + (long long)i * 20;
    u16* o = out + (long long)t * (356 + gap + nmf);
    const u16 one = bf(1.f);
    int h[10], cnt[10], mn = 20;
#pragma unroll
    for (int x = 0; x < 10; x++) { h[x] = 0; cnt[x] = 0; }
    for (int y = 0; y < 20; y++) {
        const u32 v = b[y];
#pragma unroll
        for (int x = 0; x < 10; x++) {
            const int c = v >> x & 1;
            if (c) { h[x] = y + 1; cnt[x]++; }
            o[155 + y * 10 + x] = c ? one : 0;
        }
    }
    for (int x = 0; x < 10; x++) if (h[x] < mn) mn = h[x];
#pragma unroll
    for (int x = 0; x < 10; x++) { o[x] = H20[h[x]]; o[19 + x] = H20[h[x] - cnt[x]]; }
#pragma unroll
    for (int x = 0; x < 9; x++) o[10 + x] = D10[h[x + 1] - h[x] + 20];
    for (int k = 0; k < 9; k++) {
        const int y = mn - 1 + k;
        const u32 v = y < 0 ? 1023 : y > 19 ? 0 : b[y];
#pragma unroll
        for (int x = 0; x < 10; x++) o[29 + k * 10 + x] = v >> x & 1 ? one : 0;
    }
    for (int k = 0; k < 20; k++) o[119 + k] = k == (mn < 19 ? mn : 19) ? one : 0;
    const int hd = hold[i];
    const u16* bag = BAG + 8 * g[owner ? owner[i] : i];
#pragma unroll
    for (int k = 0; k < 8; k++) { o[139 + k] = k == (hd & 7) ? one : 0; o[147 + k] = bag[k]; }
    o[355] = hd > 7 ? one : 0;
    for (int k = 0; k < nmf; k++) o[356 + gap + k] = mf[(long long)i * nmf + k];
    if (second && nmf == 51) {                                        // the piece revealed last is a T: deadline 5 instead of none
        const u8* p = q + (long long)owner[i] * 5;
        u16* f = o + 356 + gap + 24;
        if (f[5] && ((hd & 7) == 5) + (p[1] == 5) + (p[2] == 5) + (p[3] == 5) + (p[4] == 5) == 1) { f[4] = one; f[5] = 0; f[10] = f[11]; f[11] = 0; }
    }
    if (emb) {
        int* e = emb + (long long)t * 30;
        for (int y = 0; y < 20; y++) e[y] = b[y] + y * 1024;
        for (int k = 0; k < 10; k++) { const int y = mn - 1 + k; e[20 + k] = (y < 0 ? 1023 : y > 19 ? 0 : b[y]) + k * 1024; }
    }
}

// ------------------------------------------------ per state: filter and choice ------------------------------------------------
// m6_common.prefilter: union over the layers of the k best children (ties: lower index), plus child floor(u cnt).
#define MAXK 32
__global__ void filterK(const float* s, int nout, const long long* start, const int* cnt, int n, int k, const float* u, u8* keep, int* kept, int* rnd)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long long a = start[i];
    const int m = cnt[i];
    int pick = (int)(u[i] * m), total = 0;
    if (pick > m - 1) pick = m - 1;
    rnd[i] = -1;
    for (int j = 0; j < m; j++) keep[a + j] = j == pick;
    for (int l = 0; l < nout; l++) {
        int key[MAXK], who[MAXK], have = 0;                 // ascending
        for (int j = 0; j < m; j++) {
            const int x = (int)((1.0 - (double)s[(a + j) * nout + l]) * (double)(1 << 29));
            if (have == k && x >= key[k - 1]) continue;
            int at = have < k ? have++ : k - 1;
            while (at && key[at - 1] > x) { key[at] = key[at - 1]; who[at] = who[at - 1]; at--; }
            key[at] = x; who[at] = j;
        }
        for (int j = 0; j < have; j++) keep[a + who[j]] = 1;
    }
    for (int j = 0; j < m; j++) { if (j == pick) rnd[i] = total; total += keep[a + j]; }
    kept[i] = total;
}
// kept children in order; rnd becomes a position in the kept list
__global__ void keptK(const u8* keep, const long long* start, const int* cnt, int n, const long long* kstart, int* rnd, int* idx)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long at = kstart[i];
    if (rnd[i] >= 0) rnd[i] += (int)at;
    for (int j = 0; j < cnt[i]; j++) if (keep[start[i] + j]) idx[at++] = (int)(start[i] + j);
}

// best child (first among ties), with the exploration of m6_gpu_fvi.segment; m = max per layer, vc = values of the chosen
// child, c = 1 where the choice is a best move within tol. force[i] >= 0: this child is played (null = none)
__global__ void chooseK(const float* v, int nout, const long long* start, const int* cnt, int n, const u8* need, const float* u, const float* noise,
                        const int* rnd, const int* force, float epsUni, float epsSoft, float tau, float tol, int* best, float* m, float* vc, float* c)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long long a = start[i];
    const bool soft = u[i] > 1.0f - epsSoft, uni = u[i] < epsUni;
    int b = -1, bg = -1;
    float top = -1e30f, topG = -1e30f;
    float* mm = m + (long long)i * nout;
    for (int l = 0; l < nout; l++) mm[l] = 0;
    for (int j = 0; j < cnt[i]; j++) {
        const float* w = v + (a + j) * nout;
        for (int l = 0; l < nout; l++) if (w[l] > mm[l]) mm[l] = w[l];
        float x = w[need[i] - 1];
        x = x < 1e-6f ? 1e-6f : x > 1.0f - 1e-6f ? 1.0f - 1e-6f : x;
        x = logf(x / (1.0f - x));
        float z = noise[a + j];
        z = z < 1e-12f ? 1e-12f : z > 1.0f - 1e-7f ? 1.0f - 1e-7f : z;
        const float g = -logf(-logf(z));
        if (soft) x += tau * g;
        if (x > top) { top = x; b = (int)(a + j); }
        if (g > topG) { topG = g; bg = (int)(a + j); }
    }
    if (uni) b = rnd ? rnd[i] : bg;
    if (force && force[i] >= 0) b = force[i];
    best[i] = b;
    for (int l = 0; l < nout; l++) {
        const float w = b < 0 ? 0 : v[(long long)b * nout + l];
        vc[(long long)i * nout + l] = w;
        c[(long long)i * nout + l] = b >= 0 && w >= mm[l] - tol ? 1.f : 0.f;
    }
}

// ------------------------------------------------ net layers ------------------------------------------------
__device__ __forceinline__ float fromBf(u16 v) { return __uint_as_float((u32)v << 16); }
__device__ __forceinline__ u16 toBf(float v)                          // round to nearest even, like c10::BFloat16
{
    const u32 u = __float_as_uint(v);
    return v != v ? 0x7FC0 : (u16)((u + (((u >> 16) & 1) + 0x7FFF)) >> 16);
}
__device__ __forceinline__ float blockSum(float v, float* sh)
{
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    const int t = threadIdx.x;
    if (!(t & 31)) sh[t >> 5] = v;
    __syncthreads();
    const float r = sh[0] + sh[1] + sh[2] + sh[3];
    __syncthreads();
    return r;
}
#define MAXV 16                                                       // width <= 128 * MAXV

// embedding sums of the 30 indices of inputK (20 absolute rows, 10 relative ones), one thread per (row, output)
__global__ void embedK(const int* emb, int n, int w, const float* A, const float* B, u16* x, int stride)
{
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)n * 2 * w) return;
    const int i = (int)(t / (2 * w)), d = (int)(t % (2 * w)), rel = d >= w;
    const int* e = emb + (long long)i * 30 + rel * 20;
    const float* T = (rel ? B : A) + d - rel * w;
    float s = 0;
    for (int k = 0; k < (rel ? 10 : 20); k++) s += T[(long long)e[k] * w];
    x[(long long)i * stride + 356 + d] = toBf(s);
}

// one block per row: x += h (bfloat16; x row = xidx[i] or i, then only for gamma = null; h row = hidx[i] or i), then out = relu(layer norm(x)) (gamma null: relu(x))
__global__ void normK(u16* x, const int* xidx, const u16* h, const int* hidx, int n, int w, const float* gamma, const float* beta, u16* out)
{
    const int i = blockIdx.x, t = threadIdx.x, nv = w / 128;
    if (i >= n) return;
    __shared__ float sh[4];
    u16* p = x + (long long)(xidx ? xidx[i] : i) * w;
    const u16* q = h ? h + (long long)(hidx ? hidx[i] : i) * w : 0;
    float v[MAXV], sum = 0;
    for (int k = 0; k < nv; k++) {
        const int at = k * 128 + t;
        u16 b = p[at];
        if (q) { b = toBf(fromBf(b) + fromBf(q[at])); if (gamma) p[at] = b; }
        v[k] = fromBf(b); sum += v[k];
    }
    u16* o = out + (long long)i * w;
    if (!gamma) { for (int k = 0; k < nv; k++) o[k * 128 + t] = toBf(v[k] > 0 ? v[k] : 0.f); return; }
    const float mean = blockSum(sum, sh) / w;
    float sq = 0;
    for (int k = 0; k < nv; k++) sq += (v[k] - mean) * (v[k] - mean);
    const float inv = 1.f / sqrtf(blockSum(sq, sh) / w + 1e-5f);
    for (int k = 0; k < nv; k++) {
        const int at = k * 128 + t;
        const float r = (v[k] - mean) * inv * gamma[at] + beta[at];
        o[at] = toBf(r > 0 ? r : 0.f);
    }
}

// last layers in float32: x += h, layer norm + relu (gamma null: x is used as it is), output layer, monotone layers per
// head (mode 0 none, 1 running minimum, 2 product), sigmoid; kind given: then m6_common.shift with the move of the child
// (counts[kind * 8 + lines][layer]: this move counts for the head of the layer)
__global__ void headK(const u16* x, const u16* h, int n, int w, const float* gamma, const float* beta, const float* W, const float* bias,
                      int nout, const int* headStart, int mode, const u8* kind, const u8* lines, const int* idx, const u8* counts, float* out)
{
    const int i = blockIdx.x, t = threadIdx.x, nv = w / 128;
    if (i >= n) return;
    __shared__ float sh[4];
    const u16* p = x + (long long)i * w;
    float v[MAXV], sum = 0;
    for (int k = 0; k < nv; k++) {
        const int at = k * 128 + t;
        u16 b = p[at];
        if (h) b = toBf(fromBf(b) + fromBf(h[(long long)i * w + at]));
        v[k] = fromBf(b); sum += v[k];
    }
    if (gamma) {
        const float mean = blockSum(sum, sh) / w;
        float sq = 0;
        for (int k = 0; k < nv; k++) sq += (v[k] - mean) * (v[k] - mean);
        const float inv = 1.f / sqrtf(blockSum(sq, sh) / w + 1e-5f);
        for (int k = 0; k < nv; k++) {
            const int at = k * 128 + t;
            const float r = (v[k] - mean) * inv * gamma[at] + beta[at];
            v[k] = r > 0 ? r : 0.f;
        }
    }
    float acc = 0, prev = 0;
    const int j = idx ? idx[i] : i;
    const u8* cn = kind ? counts + (kind[j] * 8 + lines[j]) * nout : 0;
    for (int l = 0; l < nout; l++) {
        float s = 0;
        for (int k = 0; k < nv; k++) s += v[k] * W[l * w + k * 128 + t];
        s = blockSum(s, sh);
        if (t) continue;
        float z = s + bias[l];
        if (mode == 1) z = acc = headStart[l] ? z : (z < acc ? z : acc);
        if (mode == 2) {
            const float lp = z < 0 ? z - log1pf(expf(z)) : -log1pf(expf(-z));
            acc = headStart[l] ? lp : acc + lp;
            z = expf(acc > -1e-7f ? -1e-7f : acc);
        } else z = 1.f / (1.f + expf(-z));
        out[(long long)i * nout + l] = !cn || !cn[l] ? z : headStart[l] ? 1.f : prev;
        prev = z;
    }
}

// ------------------------------------------------ queue and state updates ------------------------------------------------
__device__ __forceinline__ int bagAfter(int g, int p) { const int r = g & ~(1 << p); return r ? r : 127; }

// u given: draws the 6th piece (g0, q -> g1, q2 as in the trainer), else g1 = g0, q2 = q. feat: m6_common.queue_feat(g1, q2)
__global__ void queueK(const u8* g0, const u8* q, const float* u, int n, const u16* BAG, u8* g1, u8* q2, u16* feat)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u8* p = q + (long long)i * 5;
    int g = g0[i], v[5];
    for (int k = 0; k < 5; k++) v[k] = p[k];
    if (u) {
        const int first = bagAfter(g, v[0]);
        for (int k = 0; k < 5; k++) g = bagAfter(g, v[k]);
        int j = (int)(u[i] * __popc(g)), b = g;
        if (j > __popc(g) - 1) j = __popc(g) - 1;
        while (j--) b &= b - 1;
        for (int k = 0; k < 4; k++) v[k] = v[k + 1];
        v[4] = __ffs(b) - 1;
        g = first;
        g1[i] = g;
        for (int k = 0; k < 5; k++) q2[(long long)i * 5 + k] = v[k];
    }
    u16* o = feat + (long long)i * 43;
    for (int k = 0; k < 5; k++) for (int c = 0; c < 7; c++) o[k * 7 + c] = v[k] == c ? 0x3F80 : 0;
    for (int k = 0; k < 5; k++) g = bagAfter(g, v[k]);
    for (int c = 0; c < 8; c++) o[35 + c] = BAG[g * 8 + c];
}

// after the choice: counters, end of games. u = [2 n] uniform. stat: dead, won, reset, cut
__global__ void endK(const int* best, const int* kp, const u8* kind, const u8* lines, int n, int nout, float resetP, int maxMoves, int nl, const float* u,
                     u8* need, u8* done, u8* age, float* c, int* bb, u8* kb, u8* lb, int* re, int* stat)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const bool dead = best[i] < 0;
    const int b = dead ? -1 : kp ? kp[best[i]] : best[i];
    const int kd = dead ? 0 : kind[b], spin = kd != 0;
    bb[i] = b; kb[i] = kd; lb[i] = dead ? 0 : lines[b];
    const int nd = (int)need[i] - spin, won = nd <= 0, dn = done[i] + spin, ag = age[i] + 1;
    const bool r = dead || u[i] < resetP || dn >= nl || ag >= maxMoves;
    float* w = c + (long long)i * nout;
    if (r) for (int l = 0; l < nout; l++) w[l] = 0;
    if (w[need[i] - 1] == 0) atomicAdd(stat + 3, 1);
    const int left = nl - dn > 1 ? nl - dn : 1;
    need[i] = won ? 1 + (int)(u[n + i] * left) : nd;
    done[i] = dn; age[i] = ag; re[i] = r;
    if (dead) atomicAdd(stat, 1);
    if (won) atomicAdd(stat + 1, 1);
    if (r) atomicAdd(stat + 2, 1);
}

// the next states: chosen child, or the next unused fresh game (rank = running count of restarts, used = earlier ones)
__global__ void nextK(const int* bb, const int* re, const long long* rank, const long long* used, int n, long long nSpare,
                      const u16* cr, const u8* ch, const u8* g1, const u8* q2,
                      const u16* sr, const u8* sh, const u8* sg, const u8* sq, const u8* sn,
                      u16* rows, u8* hold, u8* g0, u8* q, u8* need, u8* done, u8* age)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const bool r = re[i];
    const long long f = r ? (*used + rank[i] - 1) % nSpare : 0, b = bb[i];
    const u16* a = r ? sr + f * 20 : cr + b * 20;
    for (int y = 0; y < 20; y++) rows[(long long)i * 20 + y] = a[y];
    hold[i] = r ? sh[f] : ch[b];
    g0[i] = r ? sg[f] : g1[i];
    for (int k = 0; k < 5; k++) q[(long long)i * 5 + k] = r ? sq[f * 5 + k] : q2[(long long)i * 5 + k];
    if (r) { need[i] = sn[f]; done[i] = 0; age[i] = 0; }
}

// targets of a segment, all arrays [seg][n](nout): y_t = m_t + lam c_t (shift(y_{t+1}) - v_t), clamped to 0..1; last: m
__global__ void lambdaK(const float* m, const float* c, const float* v, const u8* kind, const u8* lines, const u8* counts, const int* headStart,
                        int seg, int n, int nout, float lam, float* y)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float next[MAXV];
    for (int t = seg - 1; t >= 0; t--) {
        const long long at = ((long long)t * n + i) * nout;
        const u8* cn = counts + (kind[(long long)t * n + i] * 8 + lines[(long long)t * n + i]) * nout;
        float cur[MAXV];
        for (int l = 0; l < nout; l++) {
            float x = m[at + l];
            if (t < seg - 1) {
                x += lam * c[at + l] * ((!cn[l] ? next[l] : headStart[l] ? 1.f : next[l - 1]) - v[at + l]);
                x = x < 0 ? 0 : x > 1 ? 1 : x;
            }
            cur[l] = x; y[at + l] = x;
        }
        for (int l = 0; l < nout; l++) next[l] = cur[l];
    }
}

// ------------------------------------------------ gradients ------------------------------------------------
// output layer with the product of conditional probabilities: loss = mean BCE(P_n, y); z = last hidden layer (float32)
__global__ void lossK(const float* x, const float* y, int n, int nout, const int* headStart, float* dx, float* loss)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* a = x + (long long)i * nout;
    const float* t = y + (long long)i * nout;
    float g[MAXV], acc = 0, sum = 0;
    for (int l = 0; l < nout; l++) {
        const float z = a[l], lp = z < 0 ? z - log1pf(expf(z)) : -log1pf(expf(-z));
        acc = headStart[l] ? lp : acc + lp;
        const bool cut = acc > -1e-7f;
        const float q = cut ? -1e-7f : acc, inv = -expm1f(q);         // inv = 1 - P
        sum -= t[l] * q + (1 - t[l]) * logf(inv);
        g[l] = cut ? 0.f : (1.f - inv - t[l]) / inv;
    }
    float back = 0;
    for (int l = nout - 1; l >= 0; l--) {
        back += g[l];
        dx[(long long)i * nout + l] = back / (1.f + expf(a[l])) / ((float)n * nout);
        if (headStart[l]) back = 0;
    }
    loss[i] = sum / nout;
}

// normK for training: x stays, out = relu(norm(x + h)) as bfloat16 or float32; sum receives x + h
__global__ void normFwdK(const u16* x, const u16* h, int n, int w, const float* gamma, const float* beta, u16* sum, u16* out, float* outF, float* stats)
{
    const int i = blockIdx.x, t = threadIdx.x, nv = w / 128;
    if (i >= n) return;
    __shared__ float sh[4];
    float v[MAXV], s = 0;
    for (int k = 0; k < nv; k++) {
        const long long at = (long long)i * w + k * 128 + t;
        const u16 b = h ? toBf(fromBf(x[at]) + fromBf(h[at])) : x[at];
        sum[at] = b; v[k] = fromBf(b); s += v[k];
    }
    const float mean = blockSum(s, sh) / w;
    float sq = 0;
    for (int k = 0; k < nv; k++) sq += (v[k] - mean) * (v[k] - mean);
    const float inv = 1.f / sqrtf(blockSum(sq, sh) / w + 1e-5f);
    if (!t) { stats[i * 2] = mean; stats[i * 2 + 1] = inv; }
    for (int k = 0; k < nv; k++) {
        const int c = k * 128 + t;
        float r = (v[k] - mean) * inv * gamma[c] + beta[c];
        r = r > 0 ? r : 0.f;
        if (outF) outF[(long long)i * w + c] = r; else out[(long long)i * w + c] = toBf(r);
    }
}
// backward of relu(norm(x)): d = gradient of the output (bfloat16 or float32), acc += gradient of x (starts at 0 if `first`)
__global__ void normBackK(const u16* x, const float* stats, const u16* d, const float* dF, int n, int w, const float* gamma, const float* beta, int first,
                          float* acc, float* dGamma, float* dBeta)
{
    const int i = blockIdx.x, t = threadIdx.x, nv = w / 128;
    if (i >= n) return;
    __shared__ float sh[4];
    const float mean = stats[i * 2], inv = stats[i * 2 + 1];
    float z[MAXV], g[MAXV], sg = 0, sgz = 0;
    for (int k = 0; k < nv; k++) {
        const int c = k * 128 + t;
        const long long at = (long long)i * w + c;
        z[k] = (fromBf(x[at]) - mean) * inv;
        const float up = z[k] * gamma[c] + beta[c] > 0 ? (dF ? dF[at] : fromBf(d[at])) : 0.f;
        if (up != 0) { atomicAdd(dGamma + c, up * z[k]); atomicAdd(dBeta + c, up); }
        g[k] = up * gamma[c];
        sg += g[k]; sgz += g[k] * z[k];
    }
    sg = blockSum(sg, sh) / w; sgz = blockSum(sgz, sh) / w;
    for (int k = 0; k < nv; k++) {
        const long long at = (long long)i * w + k * 128 + t;
        const float r = (g[k] - sg - z[k] * sgz) * inv;
        acc[at] = first ? r : acc[at] + r;
    }
}
// gradient of the embedding tables: every index of a row receives the gradient of the sum
__global__ void embedBackK(const int* emb, const u16* d, int n, int w, float* A, float* B)
{
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)n * 2 * w) return;
    const int i = (int)(t / (2 * w)), c = (int)(t % (2 * w)), rel = c >= w;
    const int* e = emb + (long long)i * 30 + rel * 20;
    float* T = (rel ? B : A) + c - rel * w;
    const float v = fromBf(d[t]);
    if (v != 0) for (int k = 0; k < (rel ? 10 : 20); k++) atomicAdd(T + (long long)e[k] * w, v);
}

// ------------------------------------------------ one ply deeper ------------------------------------------------
// the best k children of a state in layer `need` within `margin` of the best (ties: lower index), if the state is one of the
// first `limit` games and the best is < 1; pick[i * k + rank] = child or -1, picked[i] = number
__global__ void deepPickK(const float* v, int nout, const long long* start, const int* cnt, const long long* game, long long limit, const u8* need,
                          int n, int k, float margin, int* pick, int* picked)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    picked[i] = 0;
    if (game[i] >= limit) return;
    const long long a = start[i];
    const int l = need[i] - 1;
    float best = 0;
    for (int j = 0; j < cnt[i]; j++) { const float x = v[(a + j) * nout + l]; if (x > best) best = x; }
    if (!(best < 1)) return;
    float key[MAXK];
    int have = 0, *who = pick + (long long)i * k;
    for (int j = 0; j < cnt[i]; j++) {
        const float x = v[(a + j) * nout + l];
        if (!(x >= best - margin) || (have == k && x <= key[k - 1])) continue;
        int at = have < k ? have++ : k - 1;
        while (at && key[at - 1] < x) { key[at] = key[at - 1]; who[at] = who[at - 1]; at--; }
        key[at] = x; who[at] = (int)(a + j);
    }
    picked[i] = have;
}
// list of the picks: child (position in v) and state; kp maps kept children to children
__global__ void deepListK(const int* pick, const int* picked, const long long* at, int n, int k, const int* kp, int* z, int* child, int* state)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int j = 0; j < picked[i]; j++) {
        const int c = pick[(long long)i * k + j];
        z[at[i] + j] = c; child[at[i] + j] = kp ? kp[c] : c; state[at[i] + j] = i;
    }
}
// searched values replace the net values; in layer `need` the other children of such a state no longer compete (0)
__global__ void deepPutK(float* v, int nout, const long long* start, const int* cnt, const int* picked, const long long* at, const int* z, const float* w,
                         const u8* need, int n, float* gain)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    gain[i] = 0;
    if (!picked[i]) return;
    const int l = need[i] - 1;
    for (int j = 0; j < cnt[i]; j++) {
        bool hit = false;
        for (int p = 0; p < picked[i]; p++) hit |= z[at[i] + p] == start[i] + j;
        if (!hit) v[(start[i] + j) * nout + l] = 0;
    }
    for (int p = 0; p < picked[i]; p++) for (int k = 0; k < nout; k++) {
        const long long c = (long long)z[at[i] + p] * nout + k;
        const float x = w[(at[i] + p) * nout + k];
        if (k < 5) gain[i] += (x - v[c]) / 5;
        v[c] = x;
    }
}
// states -> (state, reveal) pairs "owners": bag = tail(g0, q)
__global__ void revealCountK(const u8* g0, const u8* q, const int* cnt, int n, int* reveals, int* pairs)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int g = g0[i];
    for (int k = 0; k < 5; k++) g = bagAfter(g, q[(long long)i * 5 + k]);
    reveals[i] = __popc(g); pairs[i] = __popc(g) * cnt[i];
}
// children x reveals, contiguous per owner; src = child, + twin for a revealed T
__global__ void revealK(const u8* g0, const u8* q, const long long* start, const int* cnt, const long long* first, const long long* pair0, int n, int twin,
                        u8* og, u8* oq, long long* ostart, int* ocnt, int* src, int* own)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u8* p = q + (long long)i * 5;
    int g = g0[i];
    const int g1 = bagAfter(g, p[0]);
    for (int k = 0; k < 5; k++) g = bagAfter(g, p[k]);
    long long s = first[i], at = pair0[i];
    for (; g; g &= g - 1, s++) {
        const int c = __ffs(g) - 1;
        og[s] = g1; ostart[s] = at; ocnt[s] = cnt[i];
        for (int k = 0; k < 4; k++) oq[s * 5 + k] = p[k + 1];
        oq[s * 5 + 4] = c;
        for (int j = 0; j < cnt[i]; j++, at++) { src[at] = (int)start[i] + j + (c == 5 ? twin : 0); own[at] = (int)s; }
    }
}
// mean over the reveals of the max over the kept children
__global__ void backupK(const float* v, int nout, const long long* kstart, const int* kcnt, const long long* first, const int* reveals, int n, float* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int l = 0; l < nout; l++) {
        float sum = 0;
        for (int r = 0; r < reveals[i]; r++) {
            const long long s = first[i] + r;
            float best = 0;
            for (int j = 0; j < kcnt[s]; j++) { const float x = v[(kstart[s] + j) * nout + l]; if (x > best) best = x; }
            sum += best;
        }
        out[(long long)i * nout + l] = sum / reveals[i];
    }
}
