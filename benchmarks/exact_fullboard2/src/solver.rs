//! Exact expectimax over (board, hold, window of 6 visible pieces, bag set) with sound bounds.
//!
//!   value(s, n) = max over plays of the current piece of chance(child, n or n - 1)
//!   chance      = mean over the piece p that is revealed next of value(child with window shifted by p)
//!
//! Every number is a pair [lo, hi] that contains the true value; a search window (a, z) only allows stopping early, so
//! a result outside the window is still a correct bound. The table keeps full 256-bit keys (no hash collisions) and
//! may forget entries, which costs time but not correctness.
use crate::movegen::*;
use crate::net::Net;

pub const T: u8 = 5;
pub const NONE: u8 = 7;
/// Added to the hold piece right after it was stored in an empty hold: the game allows one hold per piece, so the next
/// piece has to be placed (no swap back), which unlocks the hold.
pub const LOCKED: u8 = 8;
pub const FULL: u8 = 255;
pub const WIDTHS: [u8; 6] = [1, 2, 3, 5, 8, 14];
const GENS: usize = 1 << 14;
pub const TOL: f64 = 1e-6;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct State {
    pub b: Board,
    pub hold: u8,
    pub w: [u8; 6],
    pub bag: u8, // bag set left after w[5]
}
pub type Key = [u64; 4];

/// 10 x 20 bits of board + 56 bits of tag = 256 bits.
#[inline(always)]
pub fn key(b: &Board, tag: u64) -> Key {
    let p = |i: usize| b[i] as u64 | (b[i + 1] as u64) << 20 | (b[i + 2] as u64) << 40;
    [p(0) | (tag & 15) << 60, p(3) | (tag >> 4 & 15) << 60, p(6) | (tag >> 8 & 15) << 60, b[9] as u64 | (tag >> 12) << 20]
}
#[inline(always)]
fn hash(k: &Key) -> u64 {
    let mut h = 0u64;
    for v in k {
        h = (h.rotate_left(23) ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 29;
    }
    h
}
#[inline(always)]
pub fn bag_after(g: u8, p: u8) -> u8 {
    let r = g & !(1 << p);
    if r == 0 { 127 } else { r }
}

/// One entry per (board, hold, 5 visible pieces, bag set, n): bounds of the value for each piece that can be revealed next.
/// Entries of the deterministic search use slot 0.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Entry {
    k: Key,
    lo: [f32; 7],
    hi: [f32; 7],
    work: u32,
    gen: u16,
    /// Largest width at which the proof of "value = 1" failed, per revealed piece (0 = not tried).
    tried: [u8; 8],
}
/// 2-way table; the entry with the least work behind it is replaced.
pub struct Table {
    e: Vec<Entry>,
    mask: usize,
    gen: u16,
    pub used: u64,
}
impl Table {
    pub fn new(mb: usize) -> Self {
        let n = (mb << 20) / std::mem::size_of::<Entry>();
        let n = 1usize << (usize::BITS - 1 - n.leading_zeros());
        Table { e: vec![Entry { k: [0; 4], lo: [0.; 7], hi: [1.; 7], work: 0, gen: 0, tried: [0; 8] }; n], mask: n - 2, gen: 1, used: 0 }
    }
    pub fn clear(&mut self) {
        if self.gen == u16::MAX {
            for e in self.e.iter_mut() { e.gen = 0 }
            self.gen = 0;
        }
        self.gen += 1;
        self.used = 0;
    }
    #[inline(always)]
    fn find(&self, k: &Key) -> Option<&Entry> {
        let i = hash(k) as usize & self.mask;
        self.e[i..i + 2].iter().find(|e| e.k == *k && e.gen == self.gen)
    }
    #[inline(always)]
    fn put(&mut self, k: &Key, p: usize, lo: f64, hi: f64, work: u64) {
        // round outwards
        let (mut l, mut h) = (lo as f32, hi as f32);
        if l as f64 > lo { l = l.next_down() }
        if (h as f64) < hi { h = h.next_up() }
        let e = self.slot(k, work);
        e.lo[p] = l;
        e.hi[p] = h;
    }
    #[inline(always)]
    fn slot(&mut self, k: &Key, work: u64) -> &mut Entry {
        let i = hash(k) as usize & self.mask;
        let g = self.gen;
        let s = &mut self.e[i..i + 2];
        let w = work.min(u32::MAX as u64) as u32;
        let j = match s.iter().position(|e| e.gen == g && e.k == *k) {
            Some(j) => j,
            None => {
                let j = if s[0].gen != g { 0 } else if s[1].gen != g { 1 } else { (s[1].work < s[0].work) as usize };
                self.used += (s[j].gen != g) as u64;
                s[j] = Entry { k: *k, lo: [0.; 7], hi: [1.; 7], work: 0, gen: g, tried: [0; 8] };
                j
            }
        };
        s[j].work = s[j].work.saturating_add(w);
        &mut s[j]
    }
}

// ---------------------------------------------------- sound tests ----------------------------------------------------
/// Extends the seeds f through the empty cells e (4-connected).
#[inline(always)]
fn grow(f: &mut Board, e: &Board) {
    // whole vertical run of e that contains a seed, by carries
    #[inline(always)]
    fn run(s: u32, e: u32) -> u32 {
        let up = |s: u32, e: u32| (((e + s) ^ e) & e) | s;
        let u = up(s, e);
        let (r, q) = (u.reverse_bits() >> 12, e.reverse_bits() >> 12);
        up(r, q).reverse_bits() >> 12
    }
    // the seeds given to this function are whole vertical runs or are extended when they meet a neighbour
    loop {
        let mut more = 0;
        for x in 0..10 {
            let side = if x > 0 { f[x - 1] } else { 0 } | if x < 9 { f[x + 1] } else { 0 };
            let s = side & e[x] & !f[x];
            if s != 0 {
                f[x] |= run(s, e[x]);
                more = 1;
            }
        }
        if more == 0 { return }
    }
}
/// Is there an empty cell below a filled one?
#[inline(always)]
fn covered(b: &Board) -> bool {
    let mut c = 0;
    for x in 0..10 { c |= b[x] & (b[x] + 1) }
    c != 0
}
/// Empty cells that a piece could ever cover before the next line clear: 4-connected to the space above row 19, or in a
/// closed cavity of at least 4 cells (a kick can jump into one). The other empty cells are "dead" until a clear.
pub fn open_cells(b: &Board) -> Board {
    let mut e = [0u32; 10];
    let mut f = [0u32; 10];
    for x in 0..10 {
        e[x] = !b[x] & FULL20;
        f[x] = if b[x] == 0 { FULL20 } else { FULL20 & !((2u32 << (31 - b[x].leading_zeros())) - 1) };
    }
    if !covered(b) { return e }
    grow(&mut f, &e);
    let mut rest = [0u32; 10];
    let mut n = 0;
    for x in 0..10 {
        rest[x] = e[x] & !f[x];
        n += rest[x].count_ones();
    }
    while n >= 4 {
        // a cavity of 4 or more cells has a cell with two neighbours
        let (mut two, mut left) = (0, 0);
        for x in 0..10 {
            let (c, right) = (rest[x], if x < 9 { rest[x + 1] } else { 0 });
            let (u, d) = (c << 1, c >> 1);
            two |= c & ((u & d) | (left & right) | ((u | d) & (left | right)));
            left = c;
        }
        if two == 0 { break }
        let x = rest.iter().position(|&c| c != 0).unwrap();
        let mut c = [0u32; 10];
        let low = rest[x] & rest[x].wrapping_neg();
        c[x] = rest[x] & !(rest[x] + low);          // lowest vertical run
        grow(&mut c, &rest);
        let k: u32 = c.iter().map(|v| v.count_ones()).sum();
        for x in 0..10 {
            rest[x] &= !c[x];
            if k >= 4 { f[x] |= c[x] }
        }
        n -= k;
    }
    f
}

/// One representative for all boards that are the same as long as only the first T-spin counts (n = 1).
/// A dead cell can matter in two ways: its row can not be completed, and it is an empty corner of a T whose centre
/// is an open cell diagonal to it. Dead cells without an open diagonal neighbour are filled; a row that loses its last dead cell that way
/// gets one hole back at a fixed place where no piece, corner test or cavity can notice it.
pub fn canonical(b: &Board) -> Board {
    if !covered(b) { return *b }
    let o = open_cells(b);
    let mut dead = [0u32; 10];
    let mut any = 0;
    for x in 0..10 {
        dead[x] = !b[x] & FULL20 & !o[x];
        any |= dead[x];
    }
    if any == 0 { return *b }
    let at = |x: i32| if (0..10).contains(&x) { o[x as usize] } else { 0 };
    let mut r = *b;
    let (mut keep, mut near) = ([0u32; 10], [0u32; 10]);
    let mut kept = 0;
    for x in 0..10i32 {
        let side = at(x - 1) | at(x + 1);
        let diag = side << 1 | side >> 1;
        let i = x as usize;
        near[i] = diag | side | o[i] | o[i] << 1 | o[i] >> 1;
        keep[i] = dead[i] & diag;
        kept |= keep[i];
        r[i] = (b[i] | dead[i]) & !keep[i];
    }
    let mut m = any & !kept;                    // blocked rows without a kept dead cell
    let mut holes = keep;
    while m != 0 {
        let y = m.trailing_zeros();
        m &= m - 1;
        let free = |x: usize, h: &Board| {
            let mut t = h[x] << 1 | h[x] >> 1 | near[x];
            if x > 0 { t |= h[x - 1] }
            if x < 9 { t |= h[x + 1] }
            t >> y & 1 == 0
        };
        match (0..10).find(|&x| free(x, &holes)) {
            Some(x) => { r[x] &= !(1 << y); holes[x] |= 1 << y }
            None => return *b,
        }
    }
    r
}

/// Upper limit of the number of non-T pieces that can still be placed before the m-th T-spin (m = 1..=5), by cells:
/// a row can never be completed without a T, so each row keeps one empty cell; a T-spin removes at most 3 rows.
pub fn room(b: &Board) -> [i32; 5] {
    let filled: i32 = b.iter().map(|c| c.count_ones() as i32).sum();
    // m > 1: at any time at most 180 of the 200 cells are filled; m - 1 T-spins add 4 cells and remove at most 30 each.
    // No constant may stand in for these: up to 6 non-T pieces per bag come before the m-th T (24 or more for m = 5).
    let mut r = [0; 5];
    for (m, v) in r.iter_mut().enumerate() { *v = (180 - filled + 26 * m as i32) / 4 }
    // m = 1: no clear yet, so only open cells count, and a row with a dead cell may be filled up around it.
    let top = 32 - b.iter().fold(0, |a, c| a | c).leading_zeros() as i32;
    r[0] = if top <= 12 {
        // 8 empty rows alone take 72 cells = 18 pieces; at most 12 non-T pieces come before the first T
        // (6 left in this bag, 6 in the next one), so the exact number is not needed.
        const { assert!(FIRST_T_CAP >= 12 + 1) };
        FIRST_T_CAP
    } else {
        let o = open_cells(b);
        let (mut open, mut dead) = (0, 0);
        for x in 0..10 {
            open += o[x].count_ones() as i32;
            dead |= !b[x] & FULL20 & !o[x];
        }
        (open - (20 - dead.count_ones() as i32)) / 4
    };
    r
}
const FIRST_T_CAP: i32 = 18;
/// Probability that the m-th T piece comes early enough for the room, minimum over m <= n: an upper bound of the value.
/// Non-T pieces drawn before it have to be placed, except one that may stay in hold.
pub fn supply(room: &[i8; 5], hold: u8, w: &[u8], bag: Option<u8>, n: u32) -> f64 {
    let hold = hold & 7;
    let base = if hold == T { 1 } else { 0 };
    let extra = if hold != T && hold != NONE { 1 } else { 0 };
    let mut best = 1f64;
    for m in (base + 1)..=n as i32 {
        let need = m - base; // draws of T needed
        let cap = room[m as usize - 1] as i32 + 1 - extra; // non-T draws that fit
        let (mut t, mut other) = (0, 0);
        let mut p = 2.;
        for &c in w {
            if c == T {
                t += 1;
                if t == need { p = (other <= cap) as u32 as f64; break }
            } else {
                other += 1;
            }
        }
        if p > 1. {
            let Some(mut g) = bag else { return 0. };
            loop {
                let s = g.count_ones() as i32;
                if g >> T & 1 != 0 {
                    t += 1;
                    if t == need {
                        // other + 0..s-1 non-T pieces before it, all equally likely
                        p = (cap - other + 1).clamp(0, s) as f64 / s as f64;
                        break;
                    }
                    other += s - 1;
                } else {
                    other += s;
                }
                if other > cap { p = 0.; break }
                g = 127;
            }
        }
        best = best.min(p);
        if best == 0. { break }
    }
    best
}

/// FEAS[row pattern]: bit (i, j, k) = the empty cells of the row can be covered by one T (<= 3 contiguous cells),
/// i pieces I (<= 4), j pieces J / L (<= 3) and k pieces O / S / Z (<= 2). Relaxed: only the footprint in this row counts.
pub struct Feas(Vec<[u64; 3]>);
#[inline(always)]
fn fidx(i: usize, j: usize, k: usize) -> usize {
    (i.min(3) * 6 + j.min(5)) * 8 + k.min(7)
}
impl Feas {
    pub fn new() -> Self {
        fn rec(e: u32, t: usize, i: usize, j: usize, k: usize) -> bool {
            if e == 0 { return true }
            let s = e.trailing_zeros();
            let cut = |w: u32| {
                let mut r = e;
                for x in s..(s + w).min(10) {
                    if e >> x & 1 == 0 { break }
                    r &= !(1 << x);
                }
                r
            };
            (t > 0 && rec(cut(3), t - 1, i, j, k)) || (i > 0 && rec(cut(4), t, i - 1, j, k))
                || (j > 0 && rec(cut(3), t, i, j - 1, k)) || (k > 0 && rec(cut(2), t, i, j, k - 1))
        }
        let mut v = vec![[0u64; 3]; 1024];
        for (p, o) in v.iter_mut().enumerate() {
            for i in 0..4 {
                for j in 0..6 {
                    for k in 0..8 {
                        if rec(!(p as u32) & 1023, 1, i, j, k) {
                            let x = fidx(i, j, k);
                            o[x >> 6] |= 1 << (x & 63);
                        }
                    }
                }
            }
        }
        Feas(v)
    }
    #[inline(always)]
    fn ok(&self, row: u16, x: usize) -> bool {
        self.0[row as usize][x >> 6] >> (x & 63) & 1 != 0
    }
}

pub struct Stats {
    pub nodes: u64,
    pub det: u64,
    pub cut: u64,
    pub leaf: u64,
    pub gen: u64,
    /// Width of the last stage and the nodes it took.
    pub won: u8,
    pub stage: u64,
    pub etc: u64,
}
pub struct Solver<'a> {
    pub tt: Table,
    feas: &'a Feas,
    net: Option<&'a Net>,
    pub st: Stats,
    pub limit: u64,
    pub deadline: Option<std::time::Instant>,
    pub aborted: bool,
    /// Sound pruning tests on / off (off for the independent check).
    pub prune: bool,
    /// Merge boards that are equivalent for the first T-spin.
    pub merge: bool,
    pub net_from: usize,
    pub etc: bool,
    pub width: u8,
    pub lt: Lt,
    pub lstage: u8,
    /// History of placements that were part of a proof (cells added -> count); only orders moves.
    pub hist: Vec<u16>,
    pub use_hist: bool,
    pub pt: Pt,
    /// df-pn tuning: initial proof number of the move at rank r = min(base^r, cap); extra cost of a split.
    pub pn_base: f64,
    pub split_pen: u32,
    pub kmin: usize,
    /// Target width of `solve_new`.
    pub target: f64,
    /// Nodes of the short attempt per child in `chance2` (0 = none).
    pub attempt: u64,
    pub ubm: std::collections::HashMap<(Key, u8, u8), (f32, bool)>,
    pub ub_depth: u32,
    pub ub_hi: f64,
    pub ub_share: f64,
    pub free: crate::free::Free,
    pub leaf_free: u64,
    killer: [u8; 64],
    gens: Vec<Gen>,
    scratch: Vec<Board>,
}

/// Is there any T-spin placement? (cheap test first: a completable row needs its empty cells inside one T)
#[inline(always)]
pub fn spins(b: &Board) -> bool {
    let (mut c1, mut c2, mut c3, mut c4) = (0u32, 0u32, 0u32, 0u32); // rows with at least 1, 2, 3, 4 empty cells
    for x in 0..10 {
        let e = !b[x];
        c4 |= c3 & e;
        c3 |= c2 & e;
        c2 |= c1 & e;
        c1 |= e;
    }
    if !c4 & FULL20 == 0 { return false }
    let mut k = Vec::new();
    expand(b, T as usize, &mut k);
    !k.is_empty()
}

#[derive(Clone, Copy)]
struct Kid {
    b: Board,
    room: [i8; 5],
}
/// Children of (board, piece), merged by `canonical` when only one more T-spin counts.
struct Gen {
    k: Key,
    kids: Vec<Kid>,
    acc: Vec<[f32; 32]>,
}
pub struct Move {
    pub b: Board,
    pub h: u8,
    pub n: u32,
    pub s: f32,
    pub room: [i8; 5],
}

impl<'a> Solver<'a> {
    pub fn new(mb: usize, feas: &'a Feas, net: Option<&'a Net>) -> Self {
        Solver { tt: Table::new(mb), feas, net, st: Stats { nodes: 0, det: 0, cut: 0, leaf: 0, gen: 0, won: 0, stage: 0, etc: 0 }, limit: u64::MAX, deadline: None, aborted: false,
            prune: true, merge: true, net_from: 3, etc: true, width: FULL, lt: Lt::new(16), lstage: 0, hist: vec![0; 1 << 18], use_hist: false, pt: Pt::new(1), pn_base: 3., split_pen: 2, kmin: 1, target: 0.005, attempt: 2000, ubm: std::collections::HashMap::new(), ub_depth: 0, ub_hi: 1., ub_share: 0.5, free: crate::free::Free::new(), leaf_free: 0, killer: [0; 64],
            gens: (0..GENS).map(|_| Gen { k: [u64::MAX; 4], kids: Vec::new(), acc: Vec::new() }).collect(), scratch: Vec::new() }
    }
    fn tick(&mut self) {
        let c = self.st.nodes + self.st.det;
        if c >= self.limit || (c & 0xFFF == 0 && self.deadline.is_some_and(|d| std::time::Instant::now() >= d)) {
            self.aborted = true;
        }
    }

    /// May n T-spins still be possible? `first` = pieces that can be used up to the last chance for the first T-spin,
    /// `all` = pieces up to the last chance for the n-th (None = not known yet).
    fn possible(&mut self, b: &Board, hold: u8, n: u32, first: Option<&[u8]>, all: Option<&[u8]>) -> bool {
        if !self.prune { return true }
        let rows = to_rows(b);
        let count = |w: &[u8]| {
            let (mut i, mut j, mut k) = (0, 0, 0);
            for &p in w.iter().chain(std::iter::once(&(hold & 7))) {
                match p { 0 => i += 1, 1 | 2 => j += 1, 3 | 4 | 6 => k += 1, _ => {} }
            }
            (i, j, k)
        };
        if let Some(w) = first {
            let (i, j, k) = count(w);
            if i + j + k <= 4 {
                let x = fidx(i, j, k);
                // cheap pass without connectivity, then with it
                let mut m = 0u32;
                for y in 0..20 {
                    m |= (self.feas.ok(rows[y], x) as u32) << y;
                }
                if m != 0 {
                    let f = open_cells(b);
                    let mut closed = 0;
                    for c in 0..10 { closed |= !b[c] & !f[c] }
                    m &= !closed;
                }
                if m == 0 { self.st.cut += 1; return false }
            }
        }
        if let Some(w) = all {
            if n >= 2 && w.len() <= 7 {
                let (i, j, k) = count(w);
                let x = fidx(i, j + n as usize - 1, k);
                let mut e = [0u32; 11];
                let mut ok = 0;
                for r in rows {
                    e[10 - r.count_ones() as usize] += 1;
                    ok += self.feas.ok(r, x) as u32;
                }
                e[10] += 20; // rows above the field can come down
                let (mut left, mut sum) = (n, 0u32);
                for c in 1..11 {
                    let t = left.min(e[c]);
                    sum += t * c as u32;
                    left -= t;
                }
                if (ok < n && !self.feas.ok(0, x)) || sum > 4 * w.len() as u32 { self.st.cut += 1; return false }
            }
        }
        true
    }

    /// Index of the arrival by which `m` more T-spins must be done (a T piece can only be spun or held), if inside w.
    #[inline(always)]
    fn due(w: &[u8], hold: u8, m: u32) -> Option<usize> {
        let need = if hold & 7 == T { m } else { m + 1 };
        let mut k = 0;
        for (i, &p) in w.iter().enumerate() {
            if p == T {
                k += 1;
                if k == need { return Some(i) }
            }
        }
        None
    }

    /// Children of the board for one piece, from the cache.
    /// raw: no merging and no room (0 = not computed) for the width-limited stages, which only look at a few moves.
    fn gen(&mut self, b: &Board, p: u8, last: bool, acc: bool, raw_only: bool) -> usize {
        let k = key(b, p as u64 | (last as u64) << 3 | (raw_only as u64) << 4);
        let i = hash(&k) as usize & (GENS - 1);
        if self.gens[i].k != k {
            self.st.gen += 1;
            let mut raw = std::mem::take(&mut self.scratch);
            raw.clear();
            expand(b, p as usize, &mut raw);
            if last {
                for x in raw.iter_mut() { *x = canonical(x) }
                raw.sort_unstable();
                raw.dedup();
            }
            let g = &mut self.gens[i];
            g.k = k;
            g.acc.clear();
            g.kids.clear();
            g.kids.extend(raw.iter().map(|x| Kid { b: *x, room: if raw_only { [0; 5] } else { room(x).map(|v| v.min(100) as i8) } }));
            self.scratch = raw;
        }
        if acc {
            let g = &mut self.gens[i];
            if g.acc.is_empty() {
                let net = self.net.unwrap();
                if p == T || g.kids.is_empty() {
                    g.acc.extend(g.kids.iter().map(|x| net.board(&x.b)));
                } else {
                    let base = net.board(b);
                    g.acc.extend(g.kids.iter().map(|x| net.board_from(b, &base, &x.b)));
                }
            }
        }
        i
    }

    /// All moves of a decision, best first by the net (or a simple rule near the end of the visible window).
    /// c = 7 stands for "some non-T piece whose kind does not matter": it can only be swapped into hold.
    pub fn moves(&mut self, b: &Board, hold: u8, n: u32, c: u8, w: &[u8], bag: u8) -> Vec<Move> {
        let mut out = Vec::with_capacity(64);
        let net = if w.len() >= self.net_from { self.net } else { None };
        let raw = self.width != FULL;
        for i in 0..2 {
            let (p, h) = if i == 0 { (c, if hold >= LOCKED { hold - LOCKED } else { hold }) } else { (hold, c) };
            if i == 1 && (hold >= NONE || hold == c) { break }
            let m = n - (p == T) as u32;
            let g = self.gen(b, p, m == 1 && self.merge && !raw, net.is_some() && m > 0, raw);
            let g = &self.gens[g];
            let ctx = net.map(|x| x.context(h, w, bag));
            out.extend(g.kids.iter().enumerate().map(|(j, x)| Move { b: x.b, h, n: m, room: x.room, s: match (net, &ctx) {
                _ if m == 0 => f32::MAX,
                (Some(net), Some(ctx)) => net.finish(&g.acc[j], ctx, m),
                _ => heuristic(&x.b),
            } }));
        }
        if hold == NONE {
            let s = match net { Some(net) => net.finish(&net.board(b), &net.context(c, w, bag), n), None => heuristic(b) };
            out.push(Move { b: *b, h: c + LOCKED, n, s, room: room(b).map(|v| v.min(100) as i8) });
        }
        let k = self.width as usize;
        if raw && k < out.len() { out.select_nth_unstable_by(k - 1, |x, y| y.s.total_cmp(&x.s)); out.truncate(k) }
        out.sort_unstable_by(|x, y| y.s.total_cmp(&x.s));
        if raw {
            out.truncate(self.width as usize);
            for m in out.iter_mut() {
                if m.n == 1 && self.merge { m.b = canonical(&m.b) }
                m.room = room(&m.b).map(|v| v.min(100) as i8);
            }
        }
        out
    }

    /// The visible pieces w alone suffice for n T-spins.
    pub fn det(&mut self, b: &Board, hold: u8, n: u32, w: &[u8]) -> bool {
        if n == 0 { return true }
        let ts = w.iter().filter(|&&p| p == T).count() as u32 + (hold & 7 == T) as u32;
        if ts < n || w.is_empty() { return false }
        let due_n = Self::due(w, hold, n);
        let w = &w[..=due_n.unwrap_or(w.len() - 1)];
        if w.len() == 1 {
            // last chance: only a T-spin now helps, and only one is possible
            if n > 1 || !(hold == T || w[0] == T) { return false }
            self.st.leaf += 1;
            return spins(b);
        }
        // a last piece that is not T can only be swapped for a held T, so its kind does not matter
        let mut v = [0u8; 8];
        v[..w.len()].copy_from_slice(w);
        if v[w.len() - 1] != T { v[w.len() - 1] = 3 }
        let w = &v[..w.len()];
        let mut tag = hold as u64 | (n as u64) << 4 | 1 << 55;
        for (i, &p) in w.iter().enumerate() { tag |= ((p + 1) as u64) << (7 + 4 * i) }
        let ky = key(b, tag);
        if let Some(e) = self.tt.find(&ky) {
            if e.hi[0] < 0.5 || e.lo[0] > 0.5 || e.tried[0] >= self.width { return e.lo[0] > 0.5 }
        }
        self.st.det += 1;
        self.tick();
        if self.aborted { return false }
        let t0 = self.st.det;
        let first = Self::due(w, hold, 1).map_or(w, |i| &w[..=i]);
        let mut r = false;
        if self.possible(b, hold, n, Some(first), Some(w)) {
            let mv = self.moves(b, hold, n, w[0], &w[1..], 127);
            if mv.iter().any(|m| m.n == 0) {
                r = true;
            } else if w.len() > 1 {
                for m in &mv {
                    if self.prune && supply(&m.room, m.h, &w[1..], None, m.n) == 0. { self.st.cut += 1; continue }
                    if self.det(&m.b, m.h, m.n, &w[1..]) { r = true; break }
                    if self.aborted { return false }
                }
            }
        }
        if self.aborted && !r { return false }
        if r || self.width == FULL {
            let v = r as u32 as f64;
            self.tt.put(&ky, 0, v, v, self.st.det - t0);
        } else {
            let wd = self.width;
            self.tt.slot(&ky, self.st.det - t0).tried[0] = wd;
        }
        r
    }

    fn ckey(b: &Board, h: u8, n: u32, w: &[u8], bag: u8) -> Key {
        let mut tag = h as u64 | (n as u64) << 4 | (bag as u64) << 7;
        for i in 0..5 { tag |= (w[i] as u64) << (14 + 3 * i) }
        key(b, tag)
    }

    /// Bounds of the value of a decision state, given bounds that are already known. The difference is at most TOL when
    /// the value lies inside (a, z) and nothing was aborted.
    fn decide(&mut self, s: &State, n: u32, known: (f64, f64), a: f64, z: f64, ply: usize) -> (f64, f64) {
        let (lo0, hi0) = known;
        self.st.nodes += 1;
        self.tick();
        if self.aborted { return known }
        // all chances for the T-spins are visible: the value is 0 or 1
        let sure = Self::due(&s.w, s.hold, n).is_some();
        if lo0 == 0. || sure {
            if self.det(&s.b, s.hold, n, &s.w) { return (1., 1.) }
            if self.aborted { return known }
        }
        let first = Self::due(&s.w, s.hold, 1).map(|i| &s.w[..=i]);
        if sure || !self.possible(&s.b, s.hold, n, first, None) { return (0., 0.) }
        let mv = self.moves(&s.b, s.hold, n, s.w[0], &s.w[1..], s.bag);
        let (mut lo, mut hi) = (lo0, 0f64);
        for m in &mv {
            let (l, u) = self.chance(m, &s.w[1..], s.bag, a.max(lo), z.min(hi0), ply);
            lo = lo.max(l);
            hi = hi.max(u);
            if self.aborted || lo >= z || lo >= hi0 - TOL { hi = hi0; break }
        }
        (lo.max(lo0), hi.max(lo).min(hi0))
    }

    /// Mean over the revealed piece; w = 5 visible pieces, bag = set the reveal is drawn from.
    fn chance(&mut self, m: &Move, w: &[u8], bag: u8, a: f64, z: f64, ply: usize) -> (f64, f64) {
        if m.n == 0 { return (1., 1.) }
        let k = bag.count_ones() as f64;
        let (a, z) = (a * k + 1e-9, z * k - 1e-9);
        let (mut l, mut u) = ([0f64; 7], [0f64; 7]);
        let mut t = State { b: m.b, hold: m.h, w: [0; 6], bag: 0 };
        t.w[..5].copy_from_slice(w);
        let mut hi = 0.;
        for p in 0..7u8 {
            if bag >> p & 1 == 0 { continue }
            t.w[5] = p;
            u[p as usize] = if self.prune { supply(&m.room, m.h, &t.w, Some(bag_after(bag, p)), m.n) } else { 1. };
            hi += u[p as usize];
        }
        if hi <= a { return (0., hi / k) }
        let ky = Self::ckey(&m.b, m.h, m.n, w, bag);
        let mut known = false;
        if let Some(e) = self.tt.find(&ky) {
            known = true;
            for p in 0..7 { if bag >> p & 1 != 0 { l[p] = e.lo[p] as f64; u[p] = u[p].min(e.hi[p] as f64) } }
        }
        if !known && m.n > 1 {
            if let Some(e) = self.tt.find(&Self::ckey(&m.b, m.h, m.n - 1, w, bag)) {
                for p in 0..7 { if bag >> p & 1 != 0 { u[p] = u[p].min(e.hi[p] as f64) } }
            }
        }
        let (mut lo, mut hi) = (l.iter().sum::<f64>(), u.iter().sum::<f64>());
        let kl = self.killer[ply.min(63)];
        for i in 0..8u8 {
            if hi <= a || lo >= z || hi - lo <= TOL * 0.5 { break }
            let p = if i == 0 { kl } else { i - 1 };
            if bag >> p & 1 == 0 || (i > 0 && p == kl) { continue }
            let q = p as usize;
            if u[q] - l[q] <= TOL { continue }
            t.w[5] = p;
            t.bag = bag_after(bag, p);
            let t0 = self.st.nodes + self.st.det;
            let (x, y) = self.decide(&t, m.n, (l[q], u[q]), a - (hi - u[q]), z - (lo - l[q]), ply + 1);
            if self.aborted && x <= l[q] { break }
            self.tt.put(&ky, q, x, y, self.st.nodes + self.st.det - t0);
            lo += x - l[q];
            hi += y - u[q];
            if self.aborted { break }
            if hi <= a { self.killer[ply.min(63)] = p }
        }
        (lo.max(0.) / k, (hi / k).min(1.))
    }

    /// Tries to prove "value = 1" looking only at the `width` best moves of every position (a failure proves nothing).
    fn prove(&mut self, s: &State, n: u32, ply: usize) -> bool {
        self.st.nodes += 1;
        self.tick();
        if self.aborted { return false }
        if self.det(&s.b, s.hold, n, &s.w) { return true }
        if self.aborted || Self::due(&s.w, s.hold, n).is_some() { return false }
        let first = Self::due(&s.w, s.hold, 1).map(|i| &s.w[..=i]);
        if !self.possible(&s.b, s.hold, n, first, None) { return false }
        let wd = std::mem::replace(&mut self.width, FULL);
        let mut mv = self.moves(&s.b, s.hold, n, s.w[0], &s.w[1..], s.bag);
        self.width = wd;
        // a move into a position that is already proven for every reveal ends the search at once
        if n > 1 && self.etc {
            for m in &mv {
                if m.n == 0 { return true }
                if let Some(e) = self.tt.find(&Self::ckey(&m.b, m.h, m.n, &s.w[1..], s.bag)) {
                    if (0..7).all(|p| s.bag >> p & 1 == 0 || e.lo[p] > 1. - 1e-6) { self.st.etc += 1; return true }
                }
            }
        }
        mv.truncate(wd as usize);
        for m in &mv {
            if self.prove_chance(m, &s.w[1..], s.bag, ply) { return true }
            if self.aborted { return false }
        }
        false
    }
    fn prove_chance(&mut self, m: &Move, w: &[u8], bag: u8, ply: usize) -> bool {
        if m.n == 0 { return true }
        let mut t = State { b: m.b, hold: m.h, w: [0; 6], bag: 0 };
        t.w[..5].copy_from_slice(w);
        if self.prune {
            for p in 0..7u8 {
                t.w[5] = p;
                if bag >> p & 1 != 0 && supply(&m.room, m.h, &t.w, Some(bag_after(bag, p)), m.n) < 1. { return false }
            }
        }
        let ky = Self::ckey(&m.b, m.h, m.n, w, bag);
        let mut todo = bag;
        if let Some(e) = self.tt.find(&ky) {
            for p in 0..7 {
                if bag >> p & 1 == 0 { continue }
                if e.lo[p] > 1. - 1e-6 { todo &= !(1 << p) }
                else if e.hi[p] < 1. - 1e-6 || e.tried[p] >= self.width { return false }
            }
        }
        let kl = self.killer[ply.min(63)];
        for i in 0..8u8 {
            let p = if i == 0 { kl } else { i - 1 };
            if todo >> p & 1 == 0 || (i > 0 && p == kl) { continue }
            t.w[5] = p;
            t.bag = bag_after(bag, p);
            let t0 = self.st.nodes + self.st.det;
            let ok = self.prove(&t, m.n, ply + 1);
            if self.aborted && !ok { return false }
            let (work, wd) = (self.st.nodes + self.st.det - t0, self.width);
            let e = self.tt.slot(&ky, work);
            if ok { e.lo[p as usize] = 1. } else {
                e.tried[p as usize] = wd;
                self.killer[ply.min(63)] = p;
                return false;
            }
        }
        true
    }

    /// A move that reaches the value v of the state (exact play), as (board, hold, remaining n). None: v = 0 or not found.
    pub fn best_move(&mut self, s: &State, n: u32, v: f64) -> Option<(Board, u8, u32)> {
        self.width = FULL;
        let mv = self.moves(&s.b, s.hold, n, s.w[0], &s.w[1..], s.bag);
        let mut best: (f64, Option<(Board, u8, u32)>) = (-1., None);
        // moves whose value is already known to be v come first
        for m in &mv {
            let (l, _) = self.chance(m, &s.w[1..], s.bag, v - 1e-5, v - 1e-6, 0);
            if self.aborted { return best.1 }
            if l > best.0 { best = (l, Some((m.b, m.h, m.n))) }
            if l >= v - 2e-5 { break }
        }
        best.1
    }

    /// Strong but not optimal play: beam search over the visible pieces with the ordering net at the leaves. Returns the
    /// first moves of the final beam, best first.
    fn beam(&mut self, s: &State, n: u32, beam: usize) -> Vec<Move> {
        struct Node { b: Board, h: u8, n: u32, s: f32, first: usize }
        let from = std::mem::replace(&mut self.net_from, 0);
        self.width = FULL;
        let roots = self.moves(&s.b, s.hold, n, s.w[0], &s.w[1..], s.bag);
        let mut order: Vec<usize> = Vec::new();
        let mut cur: Vec<Node> = roots.iter().enumerate().map(|(i, m)| Node { b: m.b, h: m.h, n: m.n, s: m.s, first: i }).collect();
        let rank = |v: &[Node], order: &mut Vec<usize>| {
            let mut o: Vec<usize> = Vec::new();
            for x in v { if !o.contains(&x.first) { o.push(x.first) } }
            for x in order.iter() { if !o.contains(x) { o.push(*x) } }
            *order = o;
        };
        for i in 1..=6 {
            cur.sort_by(|x, y| y.s.total_cmp(&x.s));
            cur.truncate(beam);
            if cur.is_empty() { break }
            rank(&cur, &mut order);
            if i == 6 || cur[0].n == 0 { break }
            let mut next: Vec<Node> = Vec::new();
            let mut seen = std::collections::HashSet::new();
            for c in &cur {
                for m in self.moves(&c.b, c.h, c.n, s.w[i], &s.w[i + 1..], 0) {
                    if seen.insert((m.b, m.h, m.n)) { next.push(Node { b: m.b, h: m.h, n: m.n, s: m.s, first: c.first }) }
                }
            }
            cur = next;
        }
        self.net_from = from;
        let mut take: Vec<Option<Move>> = roots.into_iter().map(Some).collect();
        order.into_iter().map(|i| take[i].take().unwrap()).collect()
    }

    /// Move of the strong player: a proven win for all n if one is found within `nodes`; else the beam's favourite among
    /// its first moves that keep min(n, `keep`) further T-spins certain (as far as that can be proven quickly).
    pub fn strong_move(&mut self, s: &State, n: u32, beam: usize, nodes: u64, keep: u32) -> Option<(Board, u8, u32)> {
        self.limit = self.st.nodes + self.st.det + nodes;
        let sure = self.quick(s, n, &[1, 2]);
        self.limit = u64::MAX;
        self.aborted = false;
        if sure { return self.proven_move(s, n) }
        let mv = self.beam(s, n, beam);
        if mv.is_empty() { return None }
        if mv[0].n == 0 { return Some((mv[0].b, mv[0].h, 0)) }
        for k in (1..=keep.min(n)).rev() {
            for m in mv.iter().take(5) {
                let j = (k + m.n).saturating_sub(n);        // a T-spin now counts towards k
                let c = Move { b: m.b, h: m.h, n: j, s: 0., room: m.room };
                let mut ok = j == 0;
                self.limit = self.st.nodes + self.st.det + nodes / 4;
                for wd in [1, 2] {
                    if ok || self.aborted { break }
                    self.width = wd;
                    ok = self.prove_chance(&c, &s.w[1..], s.bag, 0);
                }
                self.width = FULL;
                self.limit = u64::MAX;
                self.aborted = false;
                if ok { return Some((m.b, m.h, m.n)) }
            }
        }
        Some((mv[0].b, mv[0].h, mv[0].n))
    }

    /// First move of a proof found by `quick` just before.
    pub fn proven_move(&mut self, s: &State, n: u32) -> Option<(Board, u8, u32)> {
        self.width = FULL;
        let mv = self.moves(&s.b, s.hold, n, s.w[0], &s.w[1..], s.bag);
        if let Some(m) = mv.iter().find(|m| m.n == 0) { return Some((m.b, m.h, 0)) }
        for m in &mv {
            if let Some(e) = self.tt.find(&Self::ckey(&m.b, m.h, m.n, &s.w[1..], s.bag)) {
                if (0..7).all(|p| s.bag >> p & 1 == 0 || e.lo[p] > 1. - 1e-6) { return Some((m.b, m.h, m.n)) }
            }
        }
        for m in &mv { if self.det_narrow(&m.b, m.h, m.n, &s.w[1..]) { return Some((m.b, m.h, m.n)) } }
        // the table lost the entry: search again without a limit
        for wd in WIDTHS {
            for m in &mv {
                self.width = wd;
                let ok = self.prove_chance(m, &s.w[1..], s.bag, 0);
                self.width = FULL;
                if ok { return Some((m.b, m.h, m.n)) }
            }
        }
        None
    }
    fn det_narrow(&mut self, b: &Board, h: u8, n: u32, w: &[u8]) -> bool {
        for wd in [1, 2] {
            self.width = wd;
            let r = self.det(b, h, n, w);
            self.width = FULL;
            if r { return true }
        }
        false
    }

    /// Quick proof attempt: "value = 1" with narrow widths only.
    pub fn quick(&mut self, s: &State, n: u32, widths: &[u8]) -> bool {
        self.aborted = false;
        let mut ok = false;
        for &wd in widths {
            self.width = wd;
            ok = self.prove(s, n, 0);
            if ok || self.aborted { break }
        }
        self.width = FULL;
        ok
    }

    /// Like `decide`, but the returned interval may be up to `d` wide (when the value lies inside (a, z)). Every interval
    /// is still a true pair of bounds; `d` only says when to stop refining.
    fn decide2(&mut self, s: &State, n: u32, known: (f64, f64), a: f64, z: f64, d: f64, ply: usize) -> (f64, f64) {
        let (lo0, hi0) = known;
        self.st.nodes += 1;
        self.tick();
        if self.aborted { return known }
        let sure = Self::due(&s.w, s.hold, n).is_some();
        if lo0 == 0. || sure {
            if self.det(&s.b, s.hold, n, &s.w) { return (1., 1.) }
            if self.aborted { return known }
        }
        let first = Self::due(&s.w, s.hold, 1).map(|i| &s.w[..=i]);
        if sure || !self.possible(&s.b, s.hold, n, first, None) { return (0., 0.) }
        let mv = self.moves(&s.b, s.hold, n, s.w[0], &s.w[1..], s.bag);
        let (mut lo, mut hi) = (lo0, 0f64);
        for m in &mv {
            let (l, u) = self.chance2(m, &s.w[1..], s.bag, a.max(lo), z.min(hi0), d, ply);
            lo = lo.max(l);
            hi = hi.max(u);
            if self.aborted || lo >= z || lo >= hi0 - d.max(TOL) { hi = hi0; break }
        }
        (lo.max(lo0), hi.max(lo).min(hi0))
    }

    /// Mean over the revealed piece with an allowed width `d` of the result. Each child may be `d` wide; width that the
    /// children already done did not use is handed to the next child, so rare and hard reveals are left wide
    /// (their probability times their width is what counts).
    fn chance2(&mut self, m: &Move, w: &[u8], bag: u8, a: f64, z: f64, d: f64, ply: usize) -> (f64, f64) {
        if m.n == 0 { return (1., 1.) }
        let k = bag.count_ones() as f64;
        let dk = d * k;
        let (a, z) = (a * k + 1e-9, z * k - 1e-9);
        let (mut l, mut u) = ([0f64; 7], [0f64; 7]);
        let mut t = State { b: m.b, hold: m.h, w: [0; 6], bag: 0 };
        t.w[..5].copy_from_slice(w);
        let mut hi = 0.;
        for p in 0..7u8 {
            if bag >> p & 1 == 0 { continue }
            t.w[5] = p;
            u[p as usize] = if self.prune { supply(&m.room, m.h, &t.w, Some(bag_after(bag, p)), m.n) } else { 1. };
            hi += u[p as usize];
        }
        // a move that cannot beat the best one by more than d needs no more work
        if hi <= a + dk { return (0., hi / k) }
        let ky = Self::ckey(&m.b, m.h, m.n, w, bag);
        let mut known = false;
        if let Some(e) = self.tt.find(&ky) {
            known = true;
            for p in 0..7 { if bag >> p & 1 != 0 { l[p] = e.lo[p] as f64; u[p] = u[p].min(e.hi[p] as f64) } }
        }
        if !known && m.n > 1 {
            if let Some(e) = self.tt.find(&Self::ckey(&m.b, m.h, m.n - 1, w, bag)) {
                for p in 0..7 { if bag >> p & 1 != 0 { u[p] = u[p].min(e.hi[p] as f64) } }
            }
        }
        let (mut lo, mut hi) = (l.iter().sum::<f64>(), u.iter().sum::<f64>());
        let kl = self.killer[ply.min(63)];
        // Phase A: every open child gets a short attempt with the base width d. Phase B: the children still open share
        // the width the finished ones did not use (equal parts), so the hard reveals are left wider.
        let saved = self.limit;
        for phase in 0..2 {
            let open: Vec<usize> = (0..7).filter(|&p| bag >> p & 1 != 0 && u[p] - l[p] > d.max(TOL)).collect();
            if open.is_empty() { break }
            let closed: f64 = (hi - lo) - open.iter().map(|&p| u[p] - l[p]).sum::<f64>();
            let share = ((dk - closed) / open.len() as f64).max(d).min(1.);
            for i in 0..8u8 {
                if hi <= a + dk || lo >= z || hi - lo <= dk.max(TOL * 0.5) { break }
                let p = if i == 0 { kl } else { i - 1 };
                if bag >> p & 1 == 0 || (i > 0 && p == kl) { continue }
                let q = p as usize;
                let cd = if phase == 0 { d } else { share };
                if u[q] - l[q] <= cd.max(TOL) { continue }
                t.w[5] = p;
                t.bag = bag_after(bag, p);
                let t0 = self.st.nodes + self.st.det;
                if phase == 0 && self.attempt > 0 { self.limit = saved.min(t0 + self.attempt) }
                let (x, y) = self.decide2(&t, m.n, (l[q], u[q]), a - (hi - u[q]), z - (lo - l[q]), cd, ply + 1);
                self.limit = saved;
                let mut local = false;
                if self.aborted && phase == 0 && self.attempt > 0 {
                    // only the short attempt ran out: not an abort of the whole search
                    let c = self.st.nodes + self.st.det;
                    if c < saved && !self.deadline.is_some_and(|dl| std::time::Instant::now() >= dl) { self.aborted = false; local = true }
                }
                if self.aborted && x <= l[q] && y >= u[q] { break }
                let (x, y) = (x.max(l[q]), y.min(u[q]));
                self.tt.put(&ky, q, x, y, self.st.nodes + self.st.det - t0);
                lo += x - l[q];
                hi += y - u[q];
                l[q] = x;
                u[q] = y;
                if self.aborted { break }
                if hi <= a && !local { self.killer[ply.min(63)] = p }
            }
            if self.aborted || hi <= a + dk || lo >= z || hi - lo <= dk.max(TOL * 0.5) { break }
        }
        (lo.max(0.) / k, (hi / k).min(1.))
    }

    /// Upper bound by full-width search to a fixed depth: all moves, all reveals, `depth` plies; below that the static
    /// bound `supply` (probability that the T pieces come while there is room). States whose T pieces are all visible
    /// are solved exactly by `det` at any depth. Every depth gives a valid upper bound, so deepening is an anytime
    /// upper bound, which the depth-first search does not have.
    fn ub(&mut self, s: &State, n: u32, depth: u32, alpha: f64) -> f64 {
        if n == 0 { return 1. }
        let ky = Self::ckey(&s.b, s.hold, n, &s.w[..5], s.bag);
        let kk = (ky, s.w[5], depth as u8);
        if let Some(&(v, exact)) = self.ubm.get(&kk) { if exact || v as f64 <= alpha { return v as f64 } }
        // a deeper result is also valid
        self.st.nodes += 1;
        self.tick();
        if self.aborted { return 1. }
        if Self::due(&s.w, s.hold, n).is_some() {
            let r = self.det(&s.b, s.hold, n, &s.w);
            if self.aborted { return 1. }
            let v = r as u32 as f32;
            self.ubm.insert(kk, (v, true));
            return v as f64;
        }
        let first = Self::due(&s.w, s.hold, 1).map(|i| &s.w[..=i]);
        if !self.possible(&s.b, s.hold, n, first, None) { self.ubm.insert(kk, (0., true)); return 0. }
        let rm = room(&s.b).map(|v| v.min(100) as i8);
        let mut stat = supply(&rm, s.hold, &s.w, Some(s.bag), n);
        // leaf: can the T-spins be made at all with the visible queue in order and the later bags in any order?
        if depth == 0 && stat > 0. && self.leaf_free > 0 && self.free.possible_ordered(s, n, self.leaf_free) == Some(false) { stat = 0. }
        if depth == 0 || stat <= alpha { self.ubm.insert(kk, (stat as f32, depth == 0)); return stat }
        let mv = self.moves(&s.b, s.hold, n, s.w[0], &s.w[1..], s.bag);
        let k = s.bag.count_ones() as f64;
        let mut best = 0f64;
        let mut cut = false;
        for m in &mv {
            if m.n == 0 { best = 1.; break }
            let (mut sum, mut left) = (0., k);
            let a = best.max(alpha);
            let mut done = true;
            for p in 0..7u8 {
                if s.bag >> p & 1 == 0 { continue }
                let mut w = [p; 6];
                w[..5].copy_from_slice(&s.w[1..]);
                let c = State { b: m.b, hold: m.h, w, bag: bag_after(s.bag, p) };
                // the child only matters if the mean can still exceed a
                let need = a * k - sum - (left - 1.);
                sum += self.ub(&c, m.n, depth - 1, need);
                left -= 1.;
                if self.aborted { return 1. }
                if sum + left <= a * k { done = false; break }
            }
            if done { best = best.max(sum / k) } else { cut = true }
            if best >= stat - 1e-12 { best = stat; break }
        }
        let v = best.min(stat);
        // with cut-offs the result is exact only above alpha: then it is stored as a bound that holds for alpha
        let exact = !cut || v > alpha;
        if exact { self.ubm.insert(kk, (v as f32 + 1e-7, true)); v } else {
            let b = v.max(alpha);
            self.ubm.insert(kk, (b as f32 + 1e-7, false));
            b
        }
    }

    /// Root matrix for the targeted refutation: children (move, reveal) of the root as states, with the T-spin count left.
    pub fn root_children(&mut self, s: &State, n: u32) -> Vec<(Board, u8, u32, Vec<(u8, State)>)> {
        let wd = std::mem::replace(&mut self.width, FULL);
        let mv = self.moves(&s.b, s.hold, n, s.w[0], &s.w[1..], s.bag);
        self.width = wd;
        mv.iter().map(|m| {
            let mut kids = Vec::new();
            for p in 0..7u8 {
                if s.bag >> p & 1 == 0 { continue }
                let mut w = [p; 6];
                w[..5].copy_from_slice(&s.w[1..]);
                kids.push((p, State { b: m.b, hold: m.h, w, bag: bag_after(s.bag, p) }));
            }
            (m.b, m.h, m.n, kids)
        }).collect()
    }

    /// Bounds with a target width: value-1 proof first, then interval search with widths 0.5, 0.2, ... down to
    /// `self.target` (each pass is complete, so there are bounds on both sides at any time).
    pub fn solve_new(&mut self, s: &State, n: u32) -> (f64, f64) {
        self.aborted = false;
        for wd in [1u8, 2, 3] {
            self.width = wd;
            let ok = self.prove(s, n, 0);
            self.width = FULL;
            if ok { return (1., 1.) }
            if self.aborted { return (0., 1.) }
        }
        let (mut lo, mut hi) = (0f64, 1f64);
        // anytime upper bound: deepening for a share of the time that is left
        if let Some(dl) = self.deadline {
            let now = std::time::Instant::now();
            let part = now + dl.saturating_duration_since(now).mul_f64(self.ub_share);
            self.deadline = Some(part);
            let wd = std::mem::replace(&mut self.width, FULL);
            let mg = std::mem::replace(&mut self.merge, false);
            while self.ub_depth <= 40 {
                let h = self.ub(s, n, self.ub_depth, -1.);
                if self.aborted { break }
                self.ub_hi = self.ub_hi.min(h);
                self.ub_depth += 1;
                if self.ub_hi <= 0. { break }
            }
            self.width = wd;
            self.merge = mg;
            self.aborted = false;
            self.deadline = Some(dl);
            hi = self.ub_hi;
            if hi <= 0. { return (0., 0.) }
        }
        for d in [0.5, 0.2, 0.08, 0.03, 0.012, 0.004] {
            if d < self.target * 0.8 - 1e-12 || hi - lo <= self.target { break }
            let (l, h) = self.decide2(s, n, (lo, hi), -1., 2., d, 0);
            lo = lo.max(l);
            if !self.aborted { hi = hi.min(h) }
            if self.aborted { break }
        }
        (lo, hi)
    }
    /// Exact value (or the best bounds found before the limit).
    pub fn solve(&mut self, s: &State, n: u32) -> (f64, f64) {
        self.aborted = false;
        for wd in WIDTHS {
            self.width = wd;
            let t0 = self.st.nodes + self.st.det;
            let ok = self.prove(s, n, 0);
            self.width = FULL;
            self.st.won = wd;
            self.st.stage = self.st.nodes + self.st.det - t0;
            if ok { return (1., 1.) }
            if self.aborted { return (0., 1.) }
        }
        self.st.won = FULL;
        let (l, h) = self.decide(s, n, (0., 1.), 1. - 1e-5, 1., 0);
        if self.aborted || l >= 1. - 1e-5 { return (l, h) }
        let (l2, h2) = self.decide(s, n, (l, h), -1., 2., 0);
        (l.max(l2), h.min(h2))
    }
}

/// Move ordering without a net: few holes, low and even surface.
fn heuristic(b: &Board) -> f32 {
    let (mut holes, mut bump, mut sum, mut prev) = (0, 0, 0, -1i32);
    for x in 0..10 {
        let h = 32 - b[x].leading_zeros() as i32;
        holes += h - b[x].count_ones() as i32;
        if prev >= 0 { bump += (h - prev).abs().min(4) }
        sum += h;
        prev = h;
    }
    -(4 * holes + bump) as f32 - 0.1 * sum as f32
}

// ------------------------------------------------ lazy-reveal proofs ------------------------------------------------
/// Compact table for the lazy prover: full key, status. Forgetting only costs time.
#[derive(Clone, Copy)]
#[repr(C, packed)]
struct Le {
    k: Key,
    work: u32,
    /// 255 = proven (value 1 for every real state that extends this abstract state), 254 = value 0 for sure,
    /// otherwise 1 + the last stage that failed (0 = nothing known).
    st: u8,
}
pub struct Lt {
    e: Vec<Le>,
    mask: usize,
    pub used: u64,
}
impl Lt {
    pub fn new(mb: usize) -> Self {
        let n = (mb << 20) / std::mem::size_of::<Le>();
        let n = 1usize << (usize::BITS - 1 - n.leading_zeros());
        Lt { e: vec![Le { k: [u64::MAX; 4], work: 0, st: 0 }; n], mask: n - 2, used: 0 }
    }
    pub fn clear(&mut self) {
        for e in self.e.iter_mut() { *e = Le { k: [u64::MAX; 4], work: 0, st: 0 } }
        self.used = 0;
    }
    #[inline(always)]
    pub fn get(&self, k: &Key) -> u8 {
        let i = hash(k) as usize & self.mask;
        for j in i..i + 2 {
            let e = self.e[j];
            let ek = e.k;
            if ek == *k { return e.st }
        }
        0
    }
    #[inline(always)]
    fn set(&mut self, k: &Key, st: u8, work: u64) {
        let i = hash(k) as usize & self.mask;
        let w = work.min(u32::MAX as u64) as u32;
        let (k0, k1) = (self.e[i].k, self.e[i + 1].k);
        let j = if k0 == *k { i } else if k1 == *k { i + 1 } else {
            let (s0, s1, w0, w1) = (self.e[i].st, self.e[i + 1].st, self.e[i].work, self.e[i + 1].work);
            let j = if s0 == 0 && k0[0] == u64::MAX { i } else if s1 == 0 && k1[0] == u64::MAX { i + 1 }
                // proven entries are worth more than failures
                else if (s0 == 255) != (s1 == 255) { if s0 == 255 { i + 1 } else { i } }
                else if w1 < w0 { i + 1 } else { i };
            if self.e[j].k[0] == u64::MAX { self.used += 1 }
            self.e[j] = Le { k: *k, work: 0, st: 0 };
            j
        };
        let old = self.e[j].st;
        // never overwrite a definite result with a failure mark
        if old < 254 || st >= 254 { self.e[j].st = st }
        let ow = self.e[j].work;
        self.e[j].work = ow.saturating_add(w);
    }
}

impl<'a> Solver<'a> {
    /// Key of an abstract state: board, hold, n, the visible pieces w (any length up to 6) and the bag set after them.
    pub fn lkey(b: &Board, h: u8, n: u32, w: &[u8], bag: u8) -> Key {
        let mut tag = h as u64 | (n as u64) << 4 | (bag as u64) << 7 | 1 << 54;
        for i in 0..6 { tag |= (if i < w.len() { w[i] } else { 7 } as u64) << (14 + 3 * i) }
        key(b, tag)
    }

    #[inline(always)]
    fn hkey(a: &Board, b: &Board, h: u8) -> usize {
        let mut x = h as u64 & 7;
        for i in 0..10 { x = (x.rotate_left(21) ^ (a[i] ^ b[i]) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) }
        (x >> 40) as usize & ((1 << 18) - 1)
    }
    /// Lazy-reveal proof of "value = 1": the player only looks at the first pieces of the queue. An abstract state is
    /// (board, hold, visible prefix w, bag set after w); the claim covers every real state that extends it, so the
    /// pieces after w are split (all cases) only when fewer than `k` pieces are visible. A policy that ignores part of
    /// the visible queue is a legal policy, hence a success is a proof for the real game. A failure proves nothing.
    pub fn lprove(&mut self, b: &Board, hold: u8, n: u32, w: &[u8], bag: u8, k: usize, ply: usize) -> bool {
        if n == 0 { return true }
        let ky = Self::lkey(b, hold, n, w, bag);
        let st = self.lt.get(&ky);
        if st == 255 { return true }
        if st == 254 || st > self.lstage { return false }
        self.st.nodes += 1;
        self.tick();
        if self.aborted { return false }
        let t0 = self.st.nodes + self.st.det;
        let l = w.len();
        let mut r = false;
        let mut sure = false;
        'x: {
            if l >= 1 {
                let wd = std::mem::replace(&mut self.width, FULL);
                let d = self.det(b, hold, n, w);
                self.width = wd;
                if d { r = true; sure = true; break 'x }
                if self.aborted { return false }
                if Self::due(w, hold, n).is_some() { sure = true; break 'x }
                let first = Self::due(w, hold, 1).map(|i| &w[..=i]);
                if !self.possible(b, hold, n, first, None) { sure = true; break 'x }
            }
            if l < k.min(6) || l == 0 {
                // split on the next hidden piece
                let rm = room(b).map(|v| v.min(100) as i8);
                let mut v = [0u8; 6];
                v[..l].copy_from_slice(w);
                if self.prune {
                    for p in 0..7u8 {
                        v[l] = p;
                        if bag >> p & 1 != 0 && supply(&rm, hold, &v[..=l], Some(bag_after(bag, p)), n) < 1. { break 'x }
                    }
                }
                let kl = self.killer[ply.min(63)];
                r = true;
                for i in 0..8u8 {
                    let p = if i == 0 { kl } else { i - 1 };
                    if bag >> p & 1 == 0 || (i > 0 && p == kl) { continue }
                    v[l] = p;
                    if !self.lprove(b, hold, n, &v[..=l], bag_after(bag, p), k, ply + 1) {
                        if self.aborted { return false }
                        self.killer[ply.min(63)] = p;
                        r = false;
                        break;
                    }
                }
            } else {
                let wd = std::mem::replace(&mut self.width, FULL);
                let mut mv = self.moves(b, hold, n, w[0], &w[1..], bag);
                self.width = wd;
                for m in &mv {
                    if m.n == 0 || self.lt.get(&Self::lkey(&m.b, m.h, m.n, &w[1..], bag)) == 255 { self.st.etc += 1; r = true; break 'x }
                }
                if self.use_hist {
                    // placements that already served in a proof first: different orders of the same pieces then meet
                    // in the same boards (transpositions)
                    let mut sc: Vec<(u16, usize)> = mv.iter().enumerate().map(|(i, m)| (self.hist[Self::hkey(b, &m.b, m.h)], i)).collect();
                    if sc.iter().any(|x| x.0 > 0) {
                        sc.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
                        let mut take: Vec<Option<Move>> = mv.into_iter().map(Some).collect();
                        mv = sc.iter().map(|x| take[x.1].take().unwrap()).collect();
                    }
                }
                mv.truncate(wd as usize);
                for m in &mv {
                    if self.lprove(&m.b, m.h, m.n, &w[1..], bag, k, ply + 1) {
                        r = true;
                        let h = &mut self.hist[Self::hkey(b, &m.b, m.h)];
                        *h = h.saturating_add(1);
                        break;
                    }
                    if self.aborted { return false }
                }
            }
        }
        let work = self.st.nodes + self.st.det - t0;
        let st = if r { 255 } else if sure { 254 } else { self.lstage + 1 };
        self.lt.set(&ky, st, work);
        r
    }

    /// Ladder of (k, width) stages. Returns the stage that proved value 1, if any.
    pub fn lazy(&mut self, s: &State, n: u32, stages: &[(usize, u8)]) -> Option<(usize, u8)> {
        self.aborted = false;
        for (i, &(k, wd)) in stages.iter().enumerate() {
            self.lstage = i as u8;
            self.width = wd;
            let ok = self.lprove(&s.b, s.hold, n, &s.w, s.bag, k, 0);
            self.width = FULL;
            if ok { return Some((k, wd)) }
            if self.aborted { return None }
        }
        None
    }
}

// ------------------------------------------- proof-number search (df-pn) --------------------------------------------
pub const INF: u32 = 1 << 30;
#[derive(Clone, Copy)]
#[repr(C)]
struct Pe {
    k: Key,
    pn: u32,
    dn: u32,
    work: u32,
    pad: u32,
}
/// 4-way table of (proof number, disproof number); the entry with the least work is replaced, results first kept.
pub struct Pt {
    e: Vec<Pe>,
    mask: usize,
    pub used: u64,
}
impl Pt {
    pub fn new(mb: usize) -> Self {
        let n = (mb << 20) / std::mem::size_of::<Pe>();
        let n = (1usize << (usize::BITS - 1 - n.leading_zeros())).max(8);
        Pt { e: vec![Pe { k: [u64::MAX; 4], pn: 1, dn: 1, work: 0, pad: 0 }; n], mask: n - 4, used: 0 }
    }
    pub fn clear(&mut self) {
        for e in self.e.iter_mut() { e.k = [u64::MAX; 4]; e.work = 0 }
        self.used = 0;
    }
    #[inline(always)]
    fn get(&self, k: &Key) -> Option<(u32, u32)> {
        let i = hash(k) as usize & self.mask;
        self.e[i..i + 4].iter().find(|e| e.k == *k).map(|e| (e.pn, e.dn))
    }
    #[inline(always)]
    fn set(&mut self, k: &Key, pn: u32, dn: u32, work: u64) {
        let i = hash(k) as usize & self.mask;
        let s = &mut self.e[i..i + 4];
        let w = work.min(u32::MAX as u64 / 2) as u32;
        let j = match s.iter().position(|e| e.k == *k) {
            Some(j) => j,
            None => {
                // empty first, then the least valuable: proofs are kept longest
                let val = |e: &Pe| if e.k[0] == u64::MAX && e.k[3] == u64::MAX { 0u64 } else { 1 + e.work as u64 + if e.pn == 0 { 1 << 33 } else if e.dn == 0 { 1 << 32 } else { 0 } };
                let j = (0..4).min_by_key(|&j| val(&s[j])).unwrap();
                if val(&s[j]) == 0 { self.used += 1 }
                s[j] = Pe { k: *k, pn: 1, dn: 1, work: 0, pad: 0 };
                j
            }
        };
        s[j].pn = pn;
        s[j].dn = dn;
        s[j].work = s[j].work.saturating_add(w).max(1);
    }
}

impl<'a> Solver<'a> {
    #[inline(always)]
    fn akey(b: &Board, h: u8, n: u32, w: &[u8], bag: u8) -> Key {
        let mut k = Self::lkey(b, h, n, w, bag);
        k[3] ^= 1 << (20 + 53 - 12);
        k
    }
    #[inline(always)]
    fn rank_pn(&self, r: usize) -> u32 {
        self.pn_base.powi(r.min(24) as i32).min(1e6) as u32
    }

    /// OR node of the lazy-reveal game: an abstract state (board, hold, visible prefix w, bag after w). Options: a move
    /// of w[0] (child sees one piece less), or a split on the next hidden piece (AND over the bag) while fewer than 6
    /// pieces are visible. pn = 0 proves value 1 for every real state that extends the abstract state; dn = 0 proves that
    /// some extension has a value below 1.
    fn mid_or(&mut self, b: &Board, hold: u8, n: u32, w: &[u8], bag: u8, tp: u32, td: u32, ply: usize) -> (u32, u32) {
        let ky = Self::lkey(b, hold, n, w, bag);
        let t0 = self.st.nodes + self.st.det;
        self.st.nodes += 1;
        self.tick();
        if self.aborted { return (1, 1) }
        let l = w.len();
        let fresh = self.pt.get(&ky).is_none();
        if fresh && l >= 1 {
            let wd = std::mem::replace(&mut self.width, FULL);
            let d = self.det(b, hold, n, w);
            self.width = wd;
            if self.aborted { return (1, 1) }
            if d { self.pt.set(&ky, 0, INF, 1); return (0, INF) }
            let first = Self::due(w, hold, 1).map(|i| &w[..=i]);
            if Self::due(w, hold, n).is_some() || !self.possible(b, hold, n, first, None) { self.pt.set(&ky, INF, 0, 1); return (INF, 0) }
        }
        // options: (key, initial pn, kind) kind = index of the move or usize::MAX for the split
        let mut mv = if l >= 1 {
            let wd = std::mem::replace(&mut self.width, FULL);
            let m = self.moves(b, hold, n, w[0], &w[1..], bag);
            self.width = wd;
            m
        } else { Vec::new() };
        if mv.iter().any(|m| m.n == 0) { self.pt.set(&ky, 0, INF, 1); return (0, INF) }
        if self.use_hist && !mv.is_empty() {
            let mut sc: Vec<(u16, usize)> = mv.iter().enumerate().map(|(i, m)| (self.hist[Self::hkey(b, &m.b, m.h)], i)).collect();
            if sc.iter().any(|x| x.0 > 0) {
                sc.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
                let mut take: Vec<Option<Move>> = mv.into_iter().map(Some).collect();
                mv = sc.iter().map(|x| take[x.1].take().unwrap()).collect();
            }
        }
        let mut opt: Vec<(Key, u32)> = mv.iter().enumerate().map(|(r, m)| (Self::lkey(&m.b, m.h, m.n, &w[1..], bag), self.rank_pn(r))).collect();
        let split = l < 6;
        if split {
            let c = bag.count_ones();
            let pen = if l < self.kmin { 1 } else { self.split_pen };
            opt.push((Self::akey(b, hold, n, w, bag), c * pen));
        }
        loop {
            let (mut pn, mut dn, mut best, mut pn2, mut bdn) = (INF, 0u32, usize::MAX, INF, 0);
            for (i, (k, init)) in opt.iter().enumerate() {
                let (p, d) = self.pt.get(k).unwrap_or((*init, 1));
                dn = (dn + d).min(INF);
                if p < pn { pn2 = pn; pn = p; best = i; bdn = d } else if p < pn2 { pn2 = p }
            }
            if opt.is_empty() { pn = INF; dn = 0 }
            if pn == 0 { dn = INF }
            if pn >= INF { pn = INF; dn = 0 }
            if pn >= tp || dn >= td || pn == 0 || dn == 0 {
                self.pt.set(&ky, pn, dn, self.st.nodes + self.st.det - t0);
                if pn == 0 && best < mv.len() {
                    let h = &mut self.hist[Self::hkey(b, &mv[best].b, mv[best].h)];
                    *h = h.saturating_add(1);
                }
                return (pn, dn);
            }
            let ctp = tp.min((pn2.saturating_add(1)).max(pn2.saturating_add(pn2 / 4)));
            let ctd = (td - dn).saturating_add(bdn).min(INF);
            if best < mv.len() {
                let m = &mv[best];
                let (mb, mh, mn) = (m.b, m.h, m.n);
                self.mid_or(&mb, mh, mn, &w[1..], bag, ctp, ctd, ply + 1);
            } else {
                self.mid_and(b, hold, n, w, bag, ctp, ctd, ply + 1);
            }
            if self.aborted { return (1, 1) }
        }
    }

    /// AND node: the next hidden piece of the abstract state is revealed.
    fn mid_and(&mut self, b: &Board, hold: u8, n: u32, w: &[u8], bag: u8, tp: u32, td: u32, ply: usize) -> (u32, u32) {
        let ky = Self::akey(b, hold, n, w, bag);
        let t0 = self.st.nodes + self.st.det;
        self.st.nodes += 1;
        let l = w.len();
        let mut v = [0u8; 6];
        v[..l].copy_from_slice(w);
        if self.prune && self.pt.get(&ky).is_none() {
            let rm = room(b).map(|v| v.min(100) as i8);
            for p in 0..7u8 {
                v[l] = p;
                if bag >> p & 1 != 0 && supply(&rm, hold, &v[..=l], Some(bag_after(bag, p)), n) < 1. {
                    self.pt.set(&ky, INF, 0, 1);
                    return (INF, 0);
                }
            }
        }
        let mut opt: Vec<(Key, u8)> = Vec::with_capacity(7);
        for p in 0..7u8 {
            if bag >> p & 1 == 0 { continue }
            v[l] = p;
            opt.push((Self::lkey(b, hold, n, &v[..=l], bag_after(bag, p)), p));
        }
        loop {
            let (mut pn, mut dn, mut best, mut dn2, mut bpn) = (0u32, INF, usize::MAX, INF, 0);
            for (i, (k, _)) in opt.iter().enumerate() {
                let (p, d) = self.pt.get(k).unwrap_or((1, 1));
                pn = (pn + p).min(INF);
                if p == 0 { continue }
                if d < dn { dn2 = dn; dn = d; best = i; bpn = p } else if d < dn2 { dn2 = d }
            }
            if pn == 0 { dn = INF }
            if dn == 0 { pn = INF }
            if pn >= tp || dn >= td || pn == 0 || dn == 0 {
                self.pt.set(&ky, pn, dn, self.st.nodes + self.st.det - t0);
                return (pn, dn);
            }
            let ctd = td.min((dn2.saturating_add(1)).max(dn2.saturating_add(dn2 / 4)));
            let ctp = (tp - pn).saturating_add(bpn).min(INF);
            let p = opt[best].1;
            v[l] = p;
            self.mid_or(b, hold, n, &v[..=l], bag_after(bag, p), ctp, ctd, ply + 1);
            if self.aborted { return (1, 1) }
        }
    }

    /// df-pn proof search of "value = 1". Some(true) = proven, Some(false) = the value is below 1, None = not decided.
    pub fn dfpn(&mut self, s: &State, n: u32) -> Option<bool> {
        self.aborted = false;
        self.width = FULL;
        let (pn, dn) = self.mid_or(&s.b, s.hold, n, &s.w, s.bag, INF, INF, 0);
        if self.aborted { return None }
        if pn == 0 { Some(true) } else if dn == 0 { Some(false) } else { None }
    }
}
