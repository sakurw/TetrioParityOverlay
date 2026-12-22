// Information-relaxation (dual, martingale-penalty) upper bound of the optimal P_n for a player who sees hold + current +
// 5 next pieces: validation in the exact pilot world of `EdgeVerify pilot-v5` (docs/DUAL_BOUND_20261222.md, G5).
//
// World conventions (tools/EdgeVerify/PilotV5.cs): pre-reveal state y = (tri, Q[0..5), b), tri = (h * S + s) * 8 + hold,
// b = 7-bag state after Q[4]. One step: p ~ uniform(b) is revealed, then Q[0] is played (place / swap / store in an
// empty hold). V*_5(y, n) = exact table V5_n<n>.u16, file order [h][qi][s * 8 + hold].
//
// Dual bound for one fully revealed sequence w (pieces Q[0..5) then w[5], w[6], ...), value function W (any):
//   G(y, p)  = max over plays c of Q[0] of W(c, (Q[1..5), p), b - p, r')      (r' = r - 1 after a T-spin, W(., 0) = 1, no play: 0)
//   z_t      = G(y_t, p_t) - mean over p in b_t of G(y_t, p)                  (zero mean for every W and every past)
//   J_t(y,r) = max over plays c [ r' == 0 ? 1 : J_{t+1}(c, r') ] - z_t        (no play: 0 - z_t = 0)
//   bound    = mean over w of J_0(start).  J_0 = V* for every w when W = V*.
// The maximum is exact: forward enumeration of every reachable (tri, r) per time step, then a backward pass.
//
// W variants: 0 exact V*_5, 1 exact + uniform noise 0.02 (hash of the state), 2 noise 0.05, 3 low bias w - 0.2 w (1 - w),
// 4 0.7 V*_5 + 0.3 V*_4 (the newest piece is partly ignored), 5 / 6 two trained nets (optional), 7 zero (= clairvoyant).
// Horizon variants: penalties only for the first H reveals, afterwards (a) the exact clairvoyant value, (b) 1 for every
// state that still has a play at depth H. Beam variants: the same penalised objective maximised by a beam of width B
// instead of exactly (a LOWER estimate of the dual value: NOT an upper bound; calibration of the full-board diagnostic).
//
//   dual_bound check <dir> [netA.f32 [netB.f32]]
//   dual_bound pilot <dir> <out.tsv> <seed> <fresh> <mid> <seqs> <threads> [netA.f32 [netB.f32]]
//       fresh starts (h = 0, hold empty, new bag): targets 3, 4, 5; mid starts per n in 3..5 with 0.2 <= V*_n <= 0.8: target n
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::os::windows::fs::FileExt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const NV: usize = 8;
const HS: [usize; 4] = [2, 4, 8, 16];
const HV: [usize; 3] = [0, 1, 5];
const BEAM_V: [usize; 4] = [1, 4, 5, 6];
const BEAMS: [usize; 3] = [1, 8, 64];
const LAM_V: [usize; 3] = [1, 5, 6];
const LAMS: [f32; 3] = [0.25, 0.5, 0.75];
const NODE_CAP: usize = 12_000_000;

struct World {
    s: usize,
    h: usize,
    off: Vec<i32>,
    child: Vec<i32>,
    shape_h: Vec<[i8; 10]>,
    roof: Vec<i16>,
}

fn read_i32(path: &str) -> Vec<i32> {
    let mut b = Vec::new();
    File::open(path).unwrap_or_else(|e| panic!("{path}: {e}")).read_to_end(&mut b).unwrap();
    b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

impl World {
    fn load(dir: &str) -> World {
        let mut hdr = [0u8; 12];
        File::open(format!("{dir}/world.bin")).unwrap().read_exact(&mut hdr).unwrap();
        let g = |i: usize| i32::from_le_bytes([hdr[i], hdr[i + 1], hdr[i + 2], hdr[i + 3]]) as usize;
        let (s, h0, h) = (g(0), g(4), g(8));
        assert_eq!(h0, 0);
        let mut sb = Vec::new();
        File::open(format!("{dir}/shapes.bin")).unwrap().read_to_end(&mut sb).unwrap();
        assert_eq!(sb.len(), s * 12);
        let mut shape_h = Vec::new();
        let mut roof = Vec::new();
        for c in sb.chunks_exact(12) {
            let mut a = [0i8; 10];
            for i in 0..10 {
                a[i] = c[i] as i8;
            }
            shape_h.push(a);
            roof.push(i16::from_le_bytes([c[10], c[11]]));
        }
        let off = read_i32(&format!("{dir}/off.i32"));
        let child = read_i32(&format!("{dir}/child.i32"));
        assert_eq!(off.len(), s * h * 14 + 1);
        World { s, h, off, child, shape_h, roof }
    }
    fn kids(&self, sh: usize, p: usize, spin: usize) -> &[i32] {
        let i = (sh * 7 + p) * 2 + spin;
        &self.child[self.off[i] as usize..self.off[i + 1] as usize]
    }
    /// PilotV5.V5Children: place the piece, swap with the hold, or store it in an empty hold.
    fn children(&self, tri: u32, piece: usize, out: &mut Vec<(u32, bool)>) {
        out.clear();
        let sh = (tri >> 3) as usize;
        let hold = (tri & 7) as usize;
        for &c in self.kids(sh, piece, 0) {
            out.push((((c as u32) << 3) | hold as u32, false));
        }
        for &c in self.kids(sh, piece, 1) {
            out.push((((c as u32) << 3) | hold as u32, true));
        }
        if hold == 7 {
            out.push((((sh as u32) << 3) | piece as u32, false));
        } else if hold != piece {
            for &c in self.kids(sh, hold, 0) {
                out.push((((c as u32) << 3) | piece as u32, false));
            }
            for &c in self.kids(sh, hold, 1) {
                out.push((((c as u32) << 3) | piece as u32, true));
            }
        }
    }
}

fn bag_next(b: u8, p: usize) -> u8 {
    let rest = (b as u32 + 1) & !(1 << p);
    (if rest == 0 { 127 } else { rest } - 1) as u8
}

/// NiQSpace.Build(k): index of (packed queue, bag state after it) in the layer files.
fn build_q(k: usize) -> (Vec<(u32, u8)>, HashMap<(u32, u8), u32>) {
    fn dfs(q: u32, len: usize, b: u8, k: usize, list: &mut Vec<(u32, u8)>, idx: &mut HashMap<(u32, u8), u32>) {
        if len == k {
            if !idx.contains_key(&(q, b)) {
                idx.insert((q, b), list.len() as u32);
                list.push((q, b));
            }
            return;
        }
        for p in 0..7 {
            if ((b as u32 + 1) >> p) & 1 != 0 {
                dfs(q | (p as u32) << (3 * len), len + 1, bag_next(b, p), k, list, idx);
            }
        }
    }
    let mut list = Vec::new();
    let mut idx = HashMap::new();
    for b0 in 0..127u8 {
        dfs(0, 0, b0, k, &mut list, &mut idx);
    }
    (list, idx)
}

struct Layer {
    file: File,
    count: usize,
    s8: usize,
}

impl Layer {
    fn open(dir: &str, k: usize, n: usize, count: usize, w: &World) -> Layer {
        let path = format!("{dir}/V{k}_n{n}.u16");
        let file = File::open(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let s8 = w.s * 8;
        assert_eq!(file.metadata().unwrap().len(), (w.h * count * s8 * 2) as u64, "{path}");
        Layer { file, count, s8 }
    }
    fn slice(&self, h: usize, qi: usize) -> Vec<u16> {
        let mut b = vec![0u8; self.s8 * 2];
        let mut at = 0;
        let off = ((h * self.count + qi) * self.s8 * 2) as u64;
        while at < b.len() {
            let n = self.file.seek_read(&mut b[at..], off + at as u64).unwrap();
            assert!(n > 0);
            at += n;
        }
        b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
    }
    fn one(&self, tri: usize, qi: usize) -> f32 {
        let (h, r) = (tri / self.s8, tri % self.s8);
        let mut b = [0u8; 2];
        self.file.seek_read(&mut b, ((h * self.count + qi) * self.s8 * 2 + r * 2) as u64).unwrap();
        u16::from_le_bytes(b) as f32 / 65535.0
    }
}

/// pilot_v5_train.MLP (depth 4): features [shape 29, height one-hot 20, hold one-hot 8, queue 43].
struct Net {
    w: usize,
    a_shape: Vec<f32>, // [S][w] incl. bias
    a_h: Vec<f32>,     // [20][w]
    a_hold: Vec<f32>,  // [8][w]
    a_q: Vec<f32>,     // [43][w] columns of the queue inputs
    w2t: Vec<f32>,     // [in][out]
    b2: Vec<f32>,
    w3t: Vec<f32>,
    b3: Vec<f32>,
    wo: Vec<f32>, // [5][w]
    bo: Vec<f32>,
}

impl Net {
    fn load(path: &str, world: &World) -> Net {
        let mut b = Vec::new();
        File::open(path).unwrap_or_else(|e| panic!("{path}: {e}")).read_to_end(&mut b).unwrap();
        let w = i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
        let f: Vec<f32> = b[4..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert_eq!(f.len(), w * 100 + w + 2 * (w * w + w) + 5 * w + 5);
        let (w1, rest) = f.split_at(w * 100);
        let (b1, rest) = rest.split_at(w);
        let (w2, rest) = rest.split_at(w * w);
        let (b2, rest) = rest.split_at(w);
        let (w3, rest) = rest.split_at(w * w);
        let (b3, rest) = rest.split_at(w);
        let (wo, bo) = rest.split_at(5 * w);
        let col = |j: usize, k: usize| w1[j * 100 + k];
        let mut a_shape = vec![0f32; world.s * w];
        for s in 0..world.s {
            let hh = &world.shape_h[s];
            for j in 0..w {
                let mut x = b1[j];
                for i in 0..10 {
                    x += col(j, i) * hh[i] as f32 / 10.0;
                }
                for i in 0..9 {
                    x += col(j, 10 + i) * (hh[i + 1] - hh[i]) as f32 / 5.0;
                }
                for i in 0..10 {
                    if (world.roof[s] >> i) & 1 != 0 {
                        x += col(j, 19 + i);
                    }
                }
                a_shape[s * w + j] = x;
            }
        }
        let grab = |from: usize, n: usize| {
            let mut v = vec![0f32; n * w];
            for i in 0..n {
                for j in 0..w {
                    v[i * w + j] = col(j, from + i);
                }
            }
            v
        };
        let tr = |m: &[f32]| {
            let mut t = vec![0f32; w * w];
            for o in 0..w {
                for i in 0..w {
                    t[i * w + o] = m[o * w + i];
                }
            }
            t
        };
        assert_eq!(world.h, 20);
        Net { w, a_shape, a_h: grab(29, 20), a_hold: grab(49, 8), a_q: grab(57, 43), w2t: tr(w2), b2: b2.to_vec(), w3t: tr(w3), b3: b3.to_vec(), wo: wo.to_vec(), bo: bo.to_vec() }
    }
    /// first-layer contribution of a queue (5 pieces, bag state after them)
    fn qvec(&self, q: u32, b: u8) -> Vec<f32> {
        let w = self.w;
        let mut v = vec![0f32; w];
        let mut add = |k: usize, sc: f32| {
            for j in 0..w {
                v[j] += sc * self.a_q[k * w + j];
            }
        };
        for i in 0..5 {
            add(i * 7 + ((q >> (3 * i)) & 7) as usize, 1.0);
        }
        let set = b as u32 + 1;
        for p in 0..7 {
            if (set >> p) & 1 != 0 {
                add(35 + p, 1.0);
            }
        }
        add(42, set.count_ones() as f32 / 7.0);
        v
    }
    fn eval(&self, world: &World, tri: u32, qv: &[f32], x1: &mut [f32], x2: &mut [f32]) -> [f32; 5] {
        let w = self.w;
        let sh = (tri >> 3) as usize;
        let (s, h, hold) = (sh % world.s, sh / world.s, (tri & 7) as usize);
        let (a, bh, c) = (&self.a_shape[s * w..(s + 1) * w], &self.a_h[h * w..(h + 1) * w], &self.a_hold[hold * w..(hold + 1) * w]);
        for j in 0..w {
            x1[j] = (a[j] + bh[j] + c[j] + qv[j]).max(0.0);
        }
        x2.copy_from_slice(&self.b2);
        for i in 0..w {
            let v = x1[i];
            if v != 0.0 {
                let r = &self.w2t[i * w..(i + 1) * w];
                for j in 0..w {
                    x2[j] += v * r[j];
                }
            }
        }
        x1.copy_from_slice(&self.b3);
        for i in 0..w {
            let v = x2[i].max(0.0);
            if v != 0.0 {
                let r = &self.w3t[i * w..(i + 1) * w];
                for j in 0..w {
                    x1[j] += v * r[j];
                }
            }
        }
        let mut out = [0f32; 5];
        for o in 0..5 {
            let r = &self.wo[o * w..(o + 1) * w];
            let mut z = self.bo[o];
            for j in 0..w {
                z += r[j] * x1[j].max(0.0);
            }
            out[o] = 1.0 / (1.0 + (-z).exp());
        }
        out
    }
}

struct Ctx {
    world: World,
    q5: Vec<(u32, u8)>,
    i5: HashMap<(u32, u8), u32>,
    i4: HashMap<(u32, u8), u32>,
    v5: Vec<Layer>, // n = 1..5
    v4: Vec<Layer>,
    nets: Vec<Net>,
}

fn load_ctx(dir: &str, nets: &[String]) -> Ctx {
    let world = World::load(dir);
    let (q5, i5) = build_q(5);
    let (q4, i4) = build_q(4);
    let v5 = (1..=5).map(|n| Layer::open(dir, 5, n, q5.len(), &world)).collect();
    let v4 = (1..=5).map(|n| Layer::open(dir, 4, n, q4.len(), &world)).collect();
    let nets = nets.iter().map(|p| Net::load(p, &world)).collect();
    Ctx { world, q5, i5, i4, v5, v4, nets }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn draw(&mut self, b: u8) -> usize {
        let set = b as u32 + 1;
        let mut k = self.below(set.count_ones() as usize);
        for p in 0..7 {
            if (set >> p) & 1 != 0 {
                if k == 0 {
                    return p;
                }
                k -= 1;
            }
        }
        unreachable!()
    }
}

fn unit_hash(a: u64, b: u64, c: u64) -> f32 {
    let mut h = a.wrapping_mul(0x9E3779B97F4A7C15) ^ b.wrapping_mul(0xD6E8FEB86659FD93) ^ c.wrapping_mul(0xC2B2AE3D27D4EB4F);
    h ^= h >> 32;
    h = h.wrapping_mul(0xBF58476D1CE4E5B9);
    h ^= h >> 29;
    h = h.wrapping_mul(0x94D049BB133111EB);
    h ^= h >> 32;
    ((h >> 11) as f64 * (1.0 / 9007199254740992.0)) as f32
}

struct Level {
    kid_start: Vec<u32>,
    kids: Vec<i32>,
    pen: Vec<f32>, // [node][NV]
    eg: Vec<f32>,  // [node][NV]
}

struct Out {
    full: [f32; NV],
    hclair: Vec<f32>, // HV x HS
    hone: Vec<f32>,   // HS (exact W)
    lam: Vec<f32>,    // LAM_V x LAMS: penalty scaled by lambda (still a valid penalty)
    beam: Vec<f32>,   // BEAM_V x BEAMS
    nodes: usize,
    max_level: usize,
    levels: usize,
}

/// seq: Q[0..5) of the start, then the reveals. bst[j] = bag state after seq[0..j) for j >= 5.
fn solve(cx: &Ctx, tri0: u32, n: usize, seq: &[u8], bst: &[u8]) -> Option<Out> {
    let w = &cx.world;
    let s8 = w.s * 8;
    let nn = cx.nets.len();
    let mut levels: Vec<Level> = Vec::new();
    let mut keys: Vec<u32> = vec![(tri0 << 3) | n as u32];
    let mut ch: Vec<(u32, bool)> = Vec::with_capacity(128);
    let mut total = 0usize;
    let mut max_level = 0usize;
    let mut x1 = vec![0f32; 256];
    let mut x2 = vec![0f32; 256];
    let mut t = 0usize;
    while !keys.is_empty() {
        if t + 6 > seq.len() {
            return None;
        }
        total += keys.len();
        max_level = max_level.max(keys.len());
        if total > NODE_CAP {
            return None;
        }
        let piece = seq[t] as usize;
        let b = bst[t + 5];
        let set = b as u32 + 1;
        let plist: Vec<usize> = (0..7).filter(|p| (set >> p) & 1 != 0).collect();
        let nb = plist.len();
        let actual = plist.iter().position(|&p| p == seq[t + 5] as usize).expect("reveal not in the bag");
        let qbase = (1..5).fold(0u32, |q, i| q | (seq[t + i] as u32) << (3 * (i - 1)));
        let qi5: Vec<usize> = plist.iter().map(|&p| cx.i5[&(qbase | (p as u32) << 12, bag_next(b, p))] as usize).collect();
        let qi4 = cx.i4[&(qbase, b)] as usize;
        // lazily read table slices: [pi][r2][h]
        let mut s5: Vec<Option<Vec<u16>>> = (0..nb * 6 * w.h).map(|_| None).collect();
        let mut s4: Vec<Option<Vec<u16>>> = (0..6 * w.h).map(|_| None).collect();
        let qv: Vec<Vec<Vec<f32>>> = cx.nets.iter().map(|net| plist.iter().map(|&p| net.qvec(qbase | (p as u32) << 12, bag_next(b, p))).collect()).collect();
        let mut net_memo: Vec<HashMap<u32, Vec<[f32; 5]>>> = (0..nn).map(|_| HashMap::new()).collect();
        let mut index: HashMap<u32, i32> = HashMap::new();
        let mut next_keys: Vec<u32> = Vec::new();
        let mut lv = Level { kid_start: Vec::with_capacity(keys.len() + 1), kids: Vec::new(), pen: vec![0f32; keys.len() * NV], eg: vec![0f32; keys.len() * NV] };
        let mut g = vec![0f32; nb * NV];
        for (i, &key) in keys.iter().enumerate() {
            let (tri, r) = (key >> 3, (key & 7) as usize);
            w.children(tri, piece, &mut ch);
            lv.kid_start.push(lv.kids.len() as u32);
            g.iter_mut().for_each(|x| *x = 0.0);
            for &(c, spin) in ch.iter() {
                let r2 = r - spin as usize;
                if r2 == 0 {
                    lv.kids.push(-1);
                    for pi in 0..nb {
                        for v in 0..NV - 1 {
                            g[pi * NV + v] = 1.0;
                        }
                    }
                    continue;
                }
                let key2 = (c << 3) | r2 as u32;
                let j = *index.entry(key2).or_insert_with(|| {
                    next_keys.push(key2);
                    next_keys.len() as i32 - 1
                });
                lv.kids.push(j);
                let (hc, rc) = (c as usize / s8, c as usize % s8);
                let slot4 = r2 * w.h + hc;
                if s4[slot4].is_none() {
                    s4[slot4] = Some(cx.v4[r2 - 1].slice(hc, qi4));
                }
                let w4 = s4[slot4].as_ref().unwrap()[rc] as f32 / 65535.0;
                for k in 0..nn {
                    if !net_memo[k].contains_key(&c) {
                        let vals: Vec<[f32; 5]> = (0..nb).map(|pi| cx.nets[k].eval(w, c, &qv[k][pi], &mut x1, &mut x2)).collect();
                        net_memo[k].insert(c, vals);
                    }
                }
                for pi in 0..nb {
                    let slot = (pi * 6 + r2) * w.h + hc;
                    if s5[slot].is_none() {
                        s5[slot] = Some(cx.v5[r2 - 1].slice(hc, qi5[pi]));
                    }
                    let e = s5[slot].as_ref().unwrap()[rc] as f32 / 65535.0;
                    let u = unit_hash(c as u64, qi5[pi] as u64, r2 as u64);
                    let gp = &mut g[pi * NV..(pi + 1) * NV];
                    let mut put = |v: usize, x: f32| {
                        if x > gp[v] {
                            gp[v] = x;
                        }
                    };
                    put(0, e);
                    put(1, (e + 0.02 * (2.0 * u - 1.0)).clamp(0.0, 1.0));
                    put(2, (e + 0.05 * (2.0 * u - 1.0)).clamp(0.0, 1.0));
                    put(3, e - 0.2 * e * (1.0 - e));
                    put(4, 0.7 * e + 0.3 * w4);
                    for k in 0..nn {
                        put(5 + k, net_memo[k][&c][pi][r2 - 1]);
                    }
                }
            }
            for v in 0..NV - 1 {
                let mut m = 0f32;
                for pi in 0..nb {
                    m += g[pi * NV + v];
                }
                m /= nb as f32;
                lv.eg[i * NV + v] = m;
                lv.pen[i * NV + v] = g[actual * NV + v] - m;
            }
        }
        lv.kid_start.push(lv.kids.len() as u32);
        levels.push(lv);
        keys = next_keys;
        t += 1;
    }
    let nl = levels.len();
    // ---- backward: exact maximum ----
    let nh = HV.len() * HS.len();
    let nc = NV + nh + HS.len() + LAM_V.len() * LAMS.len();
    // combo -> (variant, horizon, terminal one, penalty scale)
    let mut combo: Vec<(usize, usize, bool, f32)> = (0..NV).map(|v| (v, usize::MAX, false, 1.0)).collect();
    for &v in HV.iter() {
        for &h in HS.iter() {
            combo.push((v, h, false, 1.0));
        }
    }
    for &h in HS.iter() {
        combo.push((0, h, true, 1.0));
    }
    for &v in LAM_V.iter() {
        for &l in LAMS.iter() {
            combo.push((v, usize::MAX, false, l));
        }
    }
    let mut jn: Vec<f32> = Vec::new();
    for t in (0..nl).rev() {
        let lv = &levels[t];
        let cnt = lv.kid_start.len() - 1;
        let mut j = vec![0f32; cnt * nc];
        for i in 0..cnt {
            let (a, b) = (lv.kid_start[i] as usize, lv.kid_start[i + 1] as usize);
            let ji = &mut j[i * nc..(i + 1) * nc];
            if a == b {
                continue; // dead end: reward 0, penalty 0
            }
            ji.iter_mut().for_each(|x| *x = f32::NEG_INFINITY);
            for q in a..b {
                let k = lv.kids[q];
                if k < 0 {
                    ji.iter_mut().for_each(|x| *x = x.max(1.0));
                } else {
                    let jk = &jn[k as usize * nc..(k as usize + 1) * nc];
                    for c in 0..nc {
                        if jk[c] > ji[c] {
                            ji[c] = jk[c];
                        }
                    }
                }
            }
            for c in 0..nc {
                let (v, h, one, lam) = combo[c];
                if one && t == h {
                    ji[c] = 1.0;
                } else if t < h && v != NV - 1 {
                    ji[c] -= lam * lv.pen[i * NV + v];
                }
            }
        }
        jn = j;
    }
    let mut full = [0f32; NV];
    full.copy_from_slice(&jn[..NV]);
    for k in cx.nets.len()..2 {
        full[5 + k] = f32::NAN;
    }
    let mut hclair = jn[NV..NV + nh].to_vec();
    for (vi, &v) in HV.iter().enumerate() {
        if v >= 5 && v - 5 >= cx.nets.len() {
            hclair[vi * HS.len()..(vi + 1) * HS.len()].iter_mut().for_each(|x| *x = f32::NAN);
        }
    }
    let hone = jn[NV + nh..NV + nh + HS.len()].to_vec();
    let mut lam = jn[NV + nh + HS.len()..nc].to_vec();
    for (vi, &v) in LAM_V.iter().enumerate() {
        if v >= 5 && v - 5 >= cx.nets.len() {
            lam[vi * LAMS.len()..(vi + 1) * LAMS.len()].iter_mut().for_each(|x| *x = f32::NAN);
        }
    }
    // ---- beam: same objective, only the B best nodes per time step are followed ----
    let mut beam = Vec::new();
    for &v in BEAM_V.iter() {
        for &bw in BEAMS.iter() {
            if v >= 5 && v - 5 >= cx.nets.len() {
                beam.push(f32::NAN);
                continue;
            }
            let mut alive: Vec<(u32, f32)> = vec![(0, 0.0)];
            let mut best = f32::NEG_INFINITY;
            for t in 0..nl {
                let lv = &levels[t];
                let mut next: HashMap<u32, f32> = HashMap::new();
                for &(i, c) in alive.iter() {
                    let i = i as usize;
                    let c2 = c - lv.pen[i * NV + v];
                    let (a, b) = (lv.kid_start[i] as usize, lv.kid_start[i + 1] as usize);
                    if a == b {
                        best = best.max(c2);
                    }
                    for q in a..b {
                        let k = lv.kids[q];
                        if k < 0 {
                            best = best.max(c2 + 1.0);
                        } else {
                            let e = next.entry(k as u32).or_insert(f32::NEG_INFINITY);
                            if c2 > *e {
                                *e = c2;
                            }
                        }
                    }
                }
                if t + 1 >= nl {
                    break;
                }
                let eg = &levels[t + 1].eg;
                let mut cand: Vec<(u32, f32)> = next.into_iter().collect();
                // estimate of the final value of a node: cumulative penalties + mean over the next reveal of the best child value
                cand.sort_by(|x, y| (y.1 + eg[y.0 as usize * NV + v]).partial_cmp(&(x.1 + eg[x.0 as usize * NV + v])).unwrap().then(x.0.cmp(&y.0)));
                cand.truncate(bw);
                alive = cand;
                if alive.is_empty() {
                    break;
                }
            }
            beam.push(best);
        }
    }
    Some(Out { full, hclair, hone, lam, beam, nodes: total, max_level, levels: nl })
}

struct Start {
    group: String,
    tri: u32,
    qi: u32,
    targets: Vec<usize>,
}

fn stationary_q(rng: &mut Rng, fresh: bool) -> (u32, u8) {
    let mut b = 126u8;
    if !fresh {
        for _ in 0..rng.below(7) {
            let p = rng.draw(b);
            b = bag_next(b, p);
        }
    }
    let mut q = 0u32;
    for i in 0..5 {
        let p = rng.draw(b);
        q |= (p as u32) << (3 * i);
        b = bag_next(b, p);
    }
    (q, b)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "check" => check(&a[2], &a[3..]),
        "pilot" => pilot(&a),
        _ => panic!("unknown command"),
    }
}

fn check(dir: &str, nets: &[String]) {
    let cx = load_ctx(dir, nets);
    let q5 = read_i32(&format!("{dir}/q5.i32"));
    assert_eq!(q5.len(), cx.q5.len() * 9);
    for (i, &(q, b)) in cx.q5.iter().enumerate() {
        assert!(q5[i * 9] as u32 == q && q5[i * 9 + 1] as u8 == b, "q5 order differs at {i}");
        for p in 0..7 {
            let want = q5[i * 9 + 2 + p];
            let got = if ((b as u32 + 1) >> p) & 1 != 0 { cx.i5[&((q >> 3) | (p as u32) << 12, bag_next(b, p))] as i32 } else { -1 };
            assert_eq!(want, got);
        }
    }
    println!("q5 index identical to q5.i32 ({} queues), shapes {}", cx.q5.len(), cx.world.s);
    // Bellman identity of the tables at random states: V5(y) = mean_p max_c V5(c)
    let mut rng = Rng(7);
    let mut ch = Vec::new();
    let mut worst = 0f32;
    let (mut x1, mut x2) = (vec![0f32; 256], vec![0f32; 256]);
    let mut err = vec![[0f64; 5]; cx.nets.len()];
    let mut bias = vec![[0f64; 5]; cx.nets.len()];
    let m = 4000;
    for _ in 0..m {
        let tri = rng.below(cx.world.s * cx.world.h * 8) as u32;
        let (q, b) = stationary_q(&mut rng, false);
        let qi = cx.i5[&(q, b)] as usize;
        let n = 1 + rng.below(5);
        cx.world.children(tri, (q & 7) as usize, &mut ch);
        let set = b as u32 + 1;
        let mut sum = 0f32;
        for p in 0..7 {
            if (set >> p) & 1 == 0 {
                continue;
            }
            let qn = cx.i5[&((q >> 3) | (p as u32) << 12, bag_next(b, p))] as usize;
            let mut best = 0f32;
            for &(c, spin) in ch.iter() {
                let r2 = n - spin as usize;
                best = best.max(if r2 == 0 { 1.0 } else { cx.v5[r2 - 1].one(c as usize, qn) });
            }
            sum += best;
        }
        let want = cx.v5[n - 1].one(tri as usize, qi);
        worst = worst.max((sum / set.count_ones() as f32 - want).abs());
        for (k, net) in cx.nets.iter().enumerate() {
            let o = net.eval(&cx.world, tri, &net.qvec(q, b), &mut x1, &mut x2);
            for l in 0..5 {
                let d = (o[l] - cx.v5[l].one(tri as usize, qi)) as f64;
                err[k][l] += d.abs() / m as f64;
                bias[k][l] += d / m as f64;
            }
        }
    }
    println!("Bellman identity of V5 tables at {m} random states: max abs difference {worst:.2e}");
    for k in 0..cx.nets.len() {
        println!("net {k}: mean abs error vs V5 (uniform states) P1..P5 {:?} bias {:?}", err[k].map(|x| (x * 1e4).round() / 1e4), bias[k].map(|x| (x * 1e4).round() / 1e4));
    }
}

fn pilot(a: &[String]) {
    let dir = &a[2];
    let seed: u64 = a[4].parse().unwrap();
    let (n_fresh, n_mid, n_seq, threads): (usize, usize, usize, usize) = (a[5].parse().unwrap(), a[6].parse().unwrap(), a[7].parse().unwrap(), a[8].parse().unwrap());
    let cx = load_ctx(dir, &a[9..]);
    let w = &cx.world;
    let mut rng = Rng(seed);
    let mut starts: Vec<Start> = Vec::new();
    for _ in 0..n_fresh {
        let (q, b) = stationary_q(&mut rng, true);
        starts.push(Start { group: "fresh".into(), tri: ((rng.below(w.s) as u32) << 3) | 7, qi: cx.i5[&(q, b)], targets: vec![3, 4, 5] });
    }
    for n in 3..=5usize {
        let mut got = 0;
        while got < n_mid {
            let tri = rng.below(w.s * w.h * 8) as u32;
            let (q, b) = stationary_q(&mut rng, false);
            let qi = cx.i5[&(q, b)];
            let v = cx.v5[n - 1].one(tri as usize, qi as usize);
            if (0.2..=0.8).contains(&v) {
                starts.push(Start { group: format!("mid{n}"), tri, qi, targets: vec![n] });
                got += 1;
            }
        }
    }
    let mut jobs: Vec<(usize, usize, usize)> = Vec::new();
    for (i, s) in starts.iter().enumerate() {
        for &n in s.targets.iter() {
            for q in 0..n_seq {
                jobs.push((i, n, q));
            }
        }
    }
    eprintln!("starts {} jobs {}", starts.len(), jobs.len());
    let out = Mutex::new(BufWriter::new(File::create(&a[3]).unwrap()));
    {
        let mut o = out.lock().unwrap();
        let mut hdr = String::from("group\tstart\ttri\tqi\tn\tvstar\tseq\tlevels\tnodes\tmax_level");
        for v in ["exact", "noise02", "noise05", "lowbias", "blend4", "netA", "netB", "zero"] {
            hdr += &format!("\tfull_{v}");
        }
        for &v in HV.iter() {
            for &h in HS.iter() {
                hdr += &format!("\thclair_v{v}_H{h}");
            }
        }
        for &h in HS.iter() {
            hdr += &format!("\thone_v0_H{h}");
        }
        for &v in LAM_V.iter() {
            for &l in LAMS.iter() {
                hdr += &format!("\tlam_v{v}_L{}", (l * 100.0) as u32);
            }
        }
        for &v in BEAM_V.iter() {
            for &b in BEAMS.iter() {
                hdr += &format!("\tbeam_v{v}_B{b}");
            }
        }
        writeln!(o, "{hdr}").unwrap();
    }
    let next = AtomicUsize::new(0);
    let skipped = AtomicUsize::new(0);
    let t0 = std::time::Instant::now();
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let ji = next.fetch_add(1, Ordering::Relaxed);
                if ji >= jobs.len() || std::path::Path::new(&format!("{}.STOP", a[3])).exists() {
                    break;
                }
                let (si, n, q) = jobs[ji];
                let st = &starts[si];
                let (q0, b0) = cx.q5[st.qi as usize];
                let mut r = Rng(seed ^ (si as u64 + 1).wrapping_mul(0xA24BAED4963EE407) ^ (q as u64 + 1).wrapping_mul(0x9FB21C651E98DF25));
                let mut seq: Vec<u8> = (0..5).map(|i| ((q0 >> (3 * i)) & 7) as u8).collect();
                let mut bst: Vec<u8> = vec![0; 5];
                bst.push(b0);
                for _ in 0..400 {
                    let p = r.draw(*bst.last().unwrap());
                    seq.push(p as u8);
                    bst.push(bag_next(*bst.last().unwrap(), p));
                }
                let vstar = cx.v5[n - 1].one(st.tri as usize, st.qi as usize);
                match solve(&cx, st.tri, n, &seq, &bst) {
                    None => {
                        skipped.fetch_add(1, Ordering::Relaxed);
                    }
                    Some(r) => {
                        let mut line = format!("{}\t{}\t{}\t{}\t{}\t{:.6}\t{}\t{}\t{}\t{}", st.group, si, st.tri, st.qi, n, vstar, q, r.levels, r.nodes, r.max_level);
                        for x in r.full.iter().chain(r.hclair.iter()).chain(r.hone.iter()).chain(r.lam.iter()).chain(r.beam.iter()) {
                            line += &format!("\t{x:.6}");
                        }
                        let mut o = out.lock().unwrap();
                        writeln!(o, "{line}").unwrap();
                        if ji % 50 == 0 {
                            o.flush().unwrap();
                            eprintln!("{ji}/{} {:.0}s", jobs.len(), t0.elapsed().as_secs_f64());
                        }
                    }
                }
            });
        }
    });
    out.lock().unwrap().flush().unwrap();
    eprintln!("done {:.0}s skipped {}", t0.elapsed().as_secs_f64(), skipped.load(Ordering::Relaxed));
}
