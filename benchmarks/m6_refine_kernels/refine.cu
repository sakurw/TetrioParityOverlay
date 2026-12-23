// Beam search for ONE position (m6_refine.py): a few dozen nodes, every node searched for several aims n (P_n) at once. Appended to gpu_movegen/kernel.cu and
// m6_kernels/m6_fast.cu. All sizes that the host does not need stay on the GPU; arrays have fixed capacity, every kernel stops at the count it finds there.
#define NN 5                        // aims 1..5
// ctr[]: 0 boards of the frontier, 1 children, 2 critical states, 3 error bits, 4 selected children
#define ERR_CAP 64

// one thread per (board, place / swap / store) as childCountK; num must be 0 beyond the frontier (it is summed)
__global__ void rCountK(const u16* rows, const u8* hold, const int* root, const int* ctr, const u8* sq, int ply, int FC, u32* slots, int* num, int* error)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 3 * FC) return;
    const int i = t % FC, type = t / FC;
    int c = 0;
    if (i < ctr[0]) {
        const int cur = sq[root[i] * 6 + ply], pc = sourcePiece(type, cur, hold[i]);
        if (type == 2) c = pc == 8;
        else if (pc >= 0) {
            const int e = countAny(pc, rows + (long long)i * 20, slots, &c, 2ll * FC, t);
            if (e) { atomicOr(error, e); c = 0; }
        }
    }
    num[i * 3 + type] = c;
}
// end = running sum of num. Child: board, hold, kind, node, T-spins so far, parent, visible pieces (7 = none)
__global__ void rEmitK(const u16* rows, const u8* hold, const int* root, const u8* spins, const u8* sq, const u8* qv, int ply, int FC, const u32* slots, const int* num,
                       const long long* end, int CC, int* owner, u16* out, u8* kind, signed char* maxy, u8* lines, u16* pose, u8* newHold, int* croot, u8* cspins, u8* cq, int* ctr)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 3 * FC) return;
    if (t == 0) { ctr[1] = end[3 * FC - 1] <= CC ? (int)end[3 * FC - 1] : 0; ctr[2] = 0; if (end[3 * FC - 1] > CC) atomicOr(ctr + 3, ERR_CAP); }
    if (end[3 * FC - 1] > CC) return;
    const int i = t % FC, type = t / FC, m = num[i * 3 + type];
    if (!m) return;
    const long long a = end[i * 3 + type] - m;
    const int r = root[i], cur = sq[r * 6 + ply], h = hold[i];
    if (type == 2) {
        for (int y = 0; y < 20; y++) out[a * 20 + y] = rows[(long long)i * 20 + y];
        kind[a] = 0; lines[a] = 0;
    } else if (!emitAny(type ? h : cur, rows + (long long)i * 20, slots, 2ll * FC, t, m, a, owner, out, kind, maxy, lines, pose)) atomicOr(ctr + 3, ERR_EMIT);
    for (int j = 0; j < m; j++) {
        owner[a + j] = i; croot[a + j] = r; cspins[a + j] = spins[i] + (kind[a + j] != 0);
        newHold[a + j] = type == 2 ? cur + 8 : type ? cur : h > 7 ? h - 8 : h;
        for (int k = 0; k < 5; k++) cq[(a + j) * 5 + k] = qv[r * 5 + k];
    }
}
// tfeatK (width 51) for a number of states that only the GPU knows
__global__ void rFeatK(const u16* rows, const u8* hold, const u8* q, int CC, u32* slots, u16* out, int* crit, int* ctr)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ctr[1]) return;
    const u16* b = rows + (long long)i * 20;
    u32 col[10];
    toCols(b, col);
    int cnt = 0, k[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (tExists(col)) {
        const int e = countJob<5>(b, slots, &cnt, CC, 0, i);
        if (e) { atomicOr(ctr + 3, e); cnt = 0; }
        for (int j = 0; j < cnt; j++) {
            const u32 c = slots[(long long)j * CC + i];
            const int ln = c >> 18 & 63;
            k[c >> 24 & 1 ? (ln < 3 ? ln : 3) : 0]++;
            k[4 + (c >> 12 & 63) / 5]++;
        }
    }
    u16* o = out + (long long)i * 51;
#pragma unroll
    for (int j = 0; j < 8; j++) { o[j] = bf(k[j] >= 1 ? 1.f : 0.f); o[8 + j] = bf(k[j] >= 2 ? 1.f : 0.f); o[16 + j] = bf((k[j] < 8 ? k[j] : 8) * 0.25f); }
    o += 24;
#pragma unroll
    for (int j = 0; j < 27; j++) o[j] = 0;
    const int d = secondT(hold[i], q + (long long)i * 5);
    o[d - 1] = bf(1.f);
    o[5 + d] = bf(cnt ? 0.f : 1.f);
    if (d >= 2 && d <= 4 && !cnt) crit[atomicAdd(ctr + 2, 1)] = i;
}

__device__ __forceinline__ float aimValue(const float* v, int n, int spins) { return n <= spins ? 1.f : v[n - spins - 1]; }

// Order of the children for one aim, as in the reference: rank of the parent board among the boards of this aim, then place inside the parent. It decides between equal values and
// between equal boards, and it names the child (rank -> board: topf), so 32 bits hold it.
__device__ __forceinline__ int firstChild(const long long* end, int board) { return board ? (int)end[board * 3 - 1] : 0; }
__device__ __forceinline__ int childOrder(const u8* frank, const long long* end, int board, int c, int a) { return frank[board * NN + a] * 1024 + (c - firstChild(end, board)); }

// best child per (node, aim): largest value, then first in that order. list given: only these children (v is per list entry). hit: a child that completes the aim exists
__global__ void rBestK(const float* v, const int* list, int n, const int* owner, const int* croot, const u8* cspins, const u8* fmask, int fromList, const u8* frank, const long long* end, u64* best, u8* hit)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const int c = list ? list[t] : t, r = croot[c], mask = fromList ? fmask[c] : fmask[owner[c]];        // of the list: the aims that chose the child
    for (int a = 0; a < NN; a++) if (mask >> a & 1) {
        const float s = aimValue(v + (long long)t * NN, a + 1, cspins[c]);
        atomicMax(best + r * NN + a, (u64)__float_as_uint(s) << 32 | (0xFFFFFFFFu - (u32)childOrder(frank, end, owner[c], c, a)));
        if (cspins[c] > a) hit[r * NN + a] = 1;
    }
}
// value, first move and end per (node, aim); best is cleared for the next ply
__global__ void rTakeK(u64* best, u8* hit, int groups, const int* ffirst, const int* topf, const long long* end, int W, int ply, float* val, int* choice, u8* done)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    const u64 b = best[g];
    if (b && !done[g]) {
        const int o = (int)(0xFFFFFFFFu - (u32)b), board = ply ? topf[g * W + (o >> 10)] : g / NN, c = firstChild(end, board) + (o & 1023);
        val[g] = __uint_as_float((u32)(b >> 32));
        choice[g] = ply ? ffirst[board * NN + g % NN] : c;
        if (hit[g]) done[g] = 1;
    }
    best[g] = 0; hit[g] = 0;
}
__global__ void rHashK(const u16* rows, const u8* hold, const int* croot, const u8* cspins, int C, long long* key)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C) return;
    u64 h = 0x9E3779B97F4A7C15ull ^ ((u64)croot[i] << 16 | (u64)hold[i] << 8 | cspins[i]);
    const u64* b = (const u64*)(rows + (long long)i * 20);
#pragma unroll
    for (int k = 0; k < 5; k++) { h ^= b[k]; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 29; h *= 0x94D049BB133111EBull; h ^= h >> 32; }
    key[i] = (long long)h;
}
// equal states of a node: per aim the first child stays; dup = aims for which an earlier equal child competes
__global__ void rDupK(const long long* key, const long long* order, const int* owner, const u8* fmask, const u8* frank, const long long* end, int C, u8* dup)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C) return;
    const int c = (int)order[i], o = owner[c];
    int m = 0;
    for (int s = -1; s < 2; s += 2) for (int j = i + s; j >= 0 && j < C && key[j] == key[i]; j += s) {
        const int d = (int)order[j], p = owner[d];
        for (int a = 0; a < NN; a++) if ((fmask[p] & fmask[o]) >> a & 1) if (childOrder(frank, end, p, d, a) < childOrder(frank, end, o, c, a)) m |= 1 << a;
    }
    dup[c] = m;
}
// sort key per (child, aim in the list aims[na]): node * NN + aim, then value downwards; children that do not compete come last
__global__ void rKeyK(const float* v, const int* owner, const int* croot, const u8* cspins, const u8* fmask, int all, const u8* dup, const u8* done, int C, const int* aims, int na, long long* key)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= C * na) return;
    const int c = t / na, a = aims[t % na], r = croot[c], mask = all ? all : fmask[owner[c]];
    const bool in = (mask >> a & 1) && !done[r * NN + a] && !(dup && (dup[c] >> a & 1)) && (cspins[c] <= a || !dup);
    key[t] = in ? (long long)(r * NN + a) << 32 | (0x7FFFFFFFu - __float_as_uint(aimValue(v + (long long)c * NN, a + 1, cspins[c]))) : 0x7FFFFFFFFFFFFFFFll;
}
// the `top` first entries of every group: bit `aim` of sel[child]
__global__ void rTopK(const long long* key, const long long* order, const long long* start, int groups, int top, long long total, int na, u8* sel, u8* rk)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= groups * top) return;
    const int g = t / top;
    const long long p = start[g] + t % top;
    if (p >= total || (key[p] >> 32) != g) return;
    const int c = (int)(order[p] / na), w = c & ~3;
    rk[(long long)c * NN + g % NN] = t % top;
    atomicOr((u32*)(sel + w), 1u << ((c & 3) * 8 + g % NN));
}
// selected children in order -> next frontier. at = running count of selected children
__global__ void rNextK(const u8* sel, const int* at, int C, int FC, int ply, const int* owner, const u16* cr, const u8* ch, const int* croot, const u8* cspins, const int* ffirst, const u8* rk, int W,
                       u16* rows, u8* hold, int* root, u8* spins, u8* fmask, int* nfirst, u8* nrank, int* topf, int* ctr)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C) return;
    if (!i) { ctr[0] = at[C - 1] <= FC ? at[C - 1] : 0; if (at[C - 1] > FC) atomicOr(ctr + 3, ERR_CAP); }
    if (!sel[i] || at[C - 1] > FC) return;
    const int o = at[i] - 1;
    for (int y = 0; y < 20; y++) rows[(long long)o * 20 + y] = cr[(long long)i * 20 + y];
    hold[o] = ch[i]; root[o] = croot[i]; spins[o] = cspins[i]; fmask[o] = sel[i];
    for (int a = 0; a < NN; a++) {
        nfirst[o * NN + a] = ply ? ffirst[owner[i] * NN + a] : i;
        nrank[o * NN + a] = rk[(long long)i * NN + a];
        if (sel[i] >> a & 1) topf[(croot[i] * NN + a) * W + rk[(long long)i * NN + a]] = o;
    }
}
__global__ void rListK(const u8* sel, const int* at, int C, int* list, int* ctr)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C) return;
    if (!i) ctr[4] = at[C - 1];
    if (sel[i]) list[at[i] - 1] = i;
}
// the chosen first moves: board, hold, T-spin (choice -1: none)
__global__ void rChosenK(const int* choice, int groups, const u16* cr, const u8* ch, const u8* kind, u16* rows, u8* hold, u8* spin)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    const int c = choice[g];
    for (int y = 0; y < 20; y++) rows[(long long)g * 20 + y] = c < 0 ? 0 : cr[(long long)c * 20 + y];
    hold[g] = c < 0 ? 7 : ch[c]; spin[g] = c >= 0 && kind[c];
}
