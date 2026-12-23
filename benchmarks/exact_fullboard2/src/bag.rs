//! Bag-synchronous plan certificates: sound lower bounds of P_n that scale with n.
//!
//! At the start of a bag the 6 visible pieces are the first 6 of the bag, so the whole bag is known. A *plan* is a fixed
//! set of placements for the bag (which item goes where, which item stays in hold). The policy looks at the order of
//! the bag, picks a plan that this order can carry out, and plays it without looking at the next bag. The board and the
//! hold after the bag depend only on the plan, not on the order, and the next bag is a fresh uniform order, so
//!
//!     V_n(board, hold) = mean over the 5040 orders of  max over plans the order can carry out of  V_(n - t)(board', hold')
//!
//! needs no queue in its key. Any such policy is a legal policy of the real game (it ignores information), hence
//! V_n <= P_n. Orders without a plan, and everything not evaluated, count as failure, so every number is a lower bound.
use crate::movegen::*;
use crate::solver::*;
use std::collections::HashMap;

pub const NP: usize = 5040;
pub const NW: usize = 79;
pub type Cover = [u64; NW];
const NOITEM: u8 = 8;

#[derive(Clone)]
pub struct Plan {
    /// Items 0..6 = pieces of the bag by kind, 7 = the piece that was in hold. Cells in base rows (rows of the start
    /// board; rows removed by a T-spin keep their number, new rows above get new numbers).
    pub cells: [[u32; 10]; 8],
    pub clear: [u32; 8],
    pub placed: u8,
    pub left: u8,
    pub end_locked: bool,
    pub end_b: Board,
    pub end_h: u8,
    pub end_n: u32,
    pub score: f32,
    pub cover: Box<Cover>,
    pub ncover: u32,
}

pub struct Stats {
    pub evals: u64,
    pub plans: u64,
    pub beams: u64,
    pub hits: u64,
    pub oracle: u64,
    pub oracle_ok: u64,
    pub covers: u64,
    pub t_beam: f64,
    pub t_cover: f64,
    pub t_oracle: f64,
}

pub struct Memo {
    pub lo: f32,
    pub done: bool,
    /// Probability mass the node was evaluated for (larger = finer).
    pub mass: f32,
    /// Proven by the lazy-reveal prover (value 1 for any queue).
    pub lazy: bool,
    pub plans: Vec<(Plan, f32)>,
}

pub struct Bag<'a, 'b> {
    pub sv: &'b mut Solver<'a>,
    pub perms: Vec<[u8; 7]>,
    pub memo: HashMap<(Board, u8, u8), Memo>,
    pub no_oracle: std::collections::HashSet<(Board, u8, u8)>,
    pub mperm: Vec<usize>,
    /// Plans to try first at a node (from an earlier proof), with "this node was proven by the lazy prover". Hints only
    /// change the order of the search: every plan is counted again and every leaf is proven again.
    pub hints: HashMap<(Board, u8, u8), (bool, Vec<Plan>)>,
    pub hint_root: Option<(Board, u8, u32)>,
    pub st: Stats,
    pub deadline: Option<std::time::Instant>,
    pub aborted: bool,
    pub beam: usize,
    pub keep: usize,
    /// (beam width, seed orders) per round of plan search at a node.
    pub sched: Vec<(usize, usize)>,
    pub max_kids: usize,
    pub tol: f64,
    pub theta: f64,
    pub lazy_n: u32,
    pub lazy_nodes: [u64; 5],
    pub keep_pct: usize,
    pub level: usize,
    /// Table lookups also try the mirrored board (the move generator is mirror symmetric: `mirrorcheck`).
    pub use_mirror: bool,
    pub mirror_hits: u64,
    pub thetas: Vec<f64>,
    pub passes: u32,
    pub prior_scale: f32,
    pub root_beam: usize,
    pub root_plans: Vec<(Plan, f32)>,
    pub verbose: u32,
}

fn all_perms() -> Vec<[u8; 7]> {
    fn rec(cur: &mut Vec<u8>, used: u8, out: &mut Vec<[u8; 7]>) {
        if cur.len() == 7 { out.push(cur[..].try_into().unwrap()); return }
        for p in 0..7u8 {
            if used >> p & 1 == 0 {
                cur.push(p);
                rec(cur, used | 1 << p, out);
                cur.pop();
            }
        }
    }
    let mut out = Vec::with_capacity(NP);
    rec(&mut Vec::new(), 0, &mut out);
    out
}
#[inline(always)]
fn item_kind(i: u8, h0: u8) -> u8 { if i == 7 { h0 & 7 } else { i } }

impl Plan {
    /// Board after the placed items in `s` (None: a cleared row is not full, or the board leaves the field).
    pub fn board_of(&self, base: &Board, s: u8) -> Option<Board> {
        let mut c = *base;
        let mut clr = 0;
        for i in 0..8 {
            if s >> i & 1 != 0 {
                for x in 0..10 {
                    if c[x] & self.cells[i][x] != 0 { return None }
                    c[x] |= self.cells[i][x];
                }
                clr |= self.clear[i];
            }
        }
        let full = c.iter().fold(!0u32, |a, v| a & v);
        if clr & !full != 0 { return None }
        let b = clear_rows(&c, clr);
        if b.iter().any(|v| *v > FULL20) { return None }
        Some(b)
    }
}

struct Legal<'p> {
    plan: &'p Plan,
    base: Board,
    h0: u8,
    memo: [[i8; 8]; 256],
    kids: Vec<Board>,
}
impl<'p> Legal<'p> {
    fn ok(&mut self, s: u8, i: u8) -> bool {
        let m = self.memo[s as usize][i as usize];
        if m >= 0 { return m == 1 }
        let r = (|| {
            let from = self.plan.board_of(&self.base, s)?;
            let to = self.plan.board_of(&self.base, s | 1 << i)?;
            self.kids.clear();
            expand(&from, item_kind(i, self.h0) as usize, &mut self.kids);
            Some(self.kids.contains(&to))
        })().unwrap_or(false);
        self.memo[s as usize][i as usize] = r as i8;
        r
    }
}

impl<'a, 'b> Bag<'a, 'b> {
    pub fn new(sv: &'b mut Solver<'a>) -> Self {
        Bag { sv, perms: all_perms(), memo: HashMap::new(), no_oracle: std::collections::HashSet::new(), mperm: Vec::new(), hints: HashMap::new(), hint_root: None, st: Stats { evals: 0, plans: 0, beams: 0, hits: 0, oracle: 0, oracle_ok: 0, covers: 0, t_beam: 0., t_cover: 0., t_oracle: 0. }, deadline: None, aborted: false,
            beam: 24, keep: 24, sched: vec![(48, 2), (160, 4), (400, 8), (400, 16)], max_kids: 24, tol: 0.001, theta: 0.0002,
            lazy_n: 2, lazy_nodes: [100_000, 200_000, 0, 0, 0], keep_pct: 25, level: 3, use_mirror: false, mirror_hits: 0, thetas: vec![0.05, 0.01, 0.002, 0.0004], passes: 0, prior_scale: 1., root_beam: 64, root_plans: Vec::new(), verbose: 0 }
    }
    fn tick(&mut self) {
        if self.deadline.is_some_and(|d| std::time::Instant::now() >= d) { self.aborted = true }
    }

    /// Orders of the bag that can carry out the plan: exact play of (current piece, hold) with the hold rules, every
    /// placement checked with the move generator on the board of that moment.
    pub fn cover(&mut self, plan: &Plan, base: &Board, h0: u8) -> (Box<Cover>, u32) {
        let mut lg = Legal { plan, base: *base, h0, memo: [[-1; 8]; 256], kids: Vec::new() };
        Self::cover_lg(&mut lg)
    }
    fn cover_lg(lg: &mut Legal) -> (Box<Cover>, u32) {
        let h0 = lg.h0;
        let mut cov = Box::new([0u64; NW]);
        let mut n = 0;
        let start = vec![(0u8, if h0 & 7 == NONE { NOITEM } else { 7 }, h0 >= LOCKED && h0 & 7 != NONE)];
        let mut idx = 0usize;
        const FACT: [usize; 8] = [5040, 720, 120, 24, 6, 2, 1, 1];
        fn rec(lg: &mut Legal, st: &[(u8, u8, bool)], used: u8, depth: usize, idx: &mut usize, cov: &mut Cover, n: &mut u32) {
            if st.is_empty() { *idx += FACT[depth]; return }
            if depth == 7 {
                let p = lg.plan;
                if st.iter().any(|&(m, h, lk)| m == p.placed && h == p.left && lk == p.end_locked) {
                    cov[*idx >> 6] |= 1 << (*idx & 63);
                    *n += 1;
                }
                *idx += 1;
                return;
            }
            for c in 0..7u8 {
                if used >> c & 1 != 0 { continue }
                let mut next: Vec<(u8, u8, bool)> = Vec::with_capacity(st.len() * 2);
                let placed = lg.plan.placed;
                for &(m, h, lk) in st {
                    if placed >> c & 1 != 0 && lg.ok(m, c) { next.push((m | 1 << c, h, false)) }
                    if h == NOITEM { next.push((m, c, true)) }
                    // a swap, or (same kind in hold) the current piece put where the held one was planned
                    else if (!lk || item_kind(h, lg.h0) == c) && placed >> h & 1 != 0 && lg.ok(m, h) { next.push((m | 1 << h, c, false)) }
                }
                next.sort_unstable();
                next.dedup();
                rec(lg, &next, used | 1 << c, depth + 1, idx, cov, n);
            }
        }
        rec(lg, &start, 0, 0, &mut idx, &mut cov, &mut n);
        (cov, n)
    }

    /// Plans found by a beam search that plays the bag in the given order.
    pub fn beam_plans(&mut self, b: &Board, h0: u8, n: u32, order: &[u8; 7], out: &mut Vec<Plan>, seen: &mut std::collections::HashSet<([[u32; 10]; 8], u8, bool)>) {
        #[derive(Clone, Copy)]
        struct Node { b: Board, h: u8, n: u32, s: f32, parent: u32, act: u8, hi: u8 }
        self.st.beams += 1;
        let (merge, from, wd) = (self.sv.merge, self.sv.net_from, self.sv.width);
        self.sv.merge = false;
        self.sv.net_from = 0;
        self.sv.width = FULL;
        let mut layers: Vec<Vec<Node>> = vec![vec![Node { b: *b, h: h0, n, s: 0., parent: 0, act: NOITEM, hi: if h0 & 7 == NONE { NOITEM } else { 7 } }]];
        for j in 0..7 {
            let c = order[j];
            let rest = &order[j + 1..(j + 6).min(7)];
            let mut next: Vec<Node> = Vec::new();
            let mut dup = std::collections::HashSet::new();
            let cur = layers[j].clone();
            for (pi, nd) in cur.iter().enumerate() {
                if nd.n == 0 {
                    // enough T-spins: the rest of the bag does not matter, keep the node as it is
                    next.push(Node { parent: pi as u32, act: 9, ..*nd });
                    continue;
                }
                let unlocked = if nd.h >= LOCKED { nd.h - LOCKED } else { nd.h };
                for m in self.sv.moves(&nd.b, nd.h, nd.n, c, rest, 127) {
                    let (act, hi) = if m.h == c + LOCKED && nd.h == NONE { (NOITEM, c) } else if m.h == unlocked { (c, nd.hi) } else { (nd.hi, c) };
                    if dup.insert((m.b, m.h, m.n, hi)) { next.push(Node { b: m.b, h: m.h, n: m.n, s: m.s, parent: pi as u32, act, hi }) }
                }
            }
            next.sort_by(|x, y| y.s.total_cmp(&x.s));
            next.truncate(self.beam);
            layers.push(next);
        }
        self.sv.merge = merge;
        self.sv.net_from = from;
        self.sv.width = wd;
        let last = layers[7].clone();
        for (fi, f) in last.iter().enumerate().take(self.keep) {
            // path
            let mut path = Vec::new();
            let (mut d, mut i) = (7, fi);
            while d > 0 {
                let nd = layers[d][i];
                path.push((d, i));
                i = nd.parent as usize;
                d -= 1;
            }
            path.reverse();
            let mut plan = Plan { cells: [[0; 10]; 8], clear: [0; 8], placed: 0, left: f.hi, end_locked: f.h >= LOCKED && f.h & 7 != NONE, end_b: f.b, end_h: f.h, end_n: f.n,
                score: f.s, cover: Box::new([0; NW]), ncover: 0 };
            let mut map: Vec<u8> = (0..32).collect();
            let mut fresh = 32u8;
            let mut pb = *b;
            let mut ok = true;
            let mut early = false;
            for &(d, i) in &path {
                let nd = layers[d][i];
                if nd.act == 9 { early = true; break }
                if nd.act != NOITEM {
                    let it = nd.act as usize;
                    let kind = item_kind(nd.act, h0);
                    if kind == T {
                        let Some((_, tc, full)) = expand_t_info(&pb).into_iter().find(|x| x.0 == nd.b) else { ok = false; break };
                        for x in 0..10 {
                            let mut m = tc[x];
                            while m != 0 { let y = m.trailing_zeros() as usize; m &= m - 1; plan.cells[it][x] |= 1 << map[y] }
                        }
                        let mut m = full;
                        let mut nm: Vec<u8> = Vec::with_capacity(32);
                        for y in 0..32 { if full >> y & 1 == 0 { nm.push(map[y]) } }
                        while m != 0 { let y = m.trailing_zeros() as usize; m &= m - 1; plan.clear[it] |= 1 << map[y]; }
                        while nm.len() < 32 { nm.push(fresh.min(31)); fresh += 1 }
                        map = nm;
                    } else {
                        for x in 0..10 {
                            let mut m = nd.b[x] ^ pb[x];
                            while m != 0 { let y = m.trailing_zeros() as usize; m &= m - 1; plan.cells[it][x] |= 1 << map[y] }
                        }
                    }
                    plan.placed |= 1 << it;
                }
                pb = nd.b;
            }
            // base rows are numbered 0..19 for the start board and from 20 on for rows that came down later
            if !ok || fresh > 32 + 11 { continue }
            if early {
                // The beam stopped planning once the T-spins were done. Such a plan is only usable at the last level
                // (end_n = 0), where the state after the bag does not matter: the order has to reach `placed` at some
                // moment, which `cover_any` tests.
                plan.left = 255;
            } else if plan.board_of(b, plan.placed) != Some(f.b) { continue }
            if !seen.insert((plan.cells, plan.left, plan.end_locked)) { continue }
            self.st.plans += 1;
            out.push(plan);
        }
    }

    /// Like `cover` for a plan that ends in the middle of the bag (all T-spins done): the order only has to reach the
    /// set of placed items at some moment.
    pub fn cover_any(&mut self, plan: &Plan, base: &Board, h0: u8) -> (Box<Cover>, u32) {
        let mut lg = Legal { plan, base: *base, h0, memo: [[-1; 8]; 256], kids: Vec::new() };
        Self::cover_any_lg(&mut lg)
    }
    fn cover_any_lg(lg: &mut Legal) -> (Box<Cover>, u32) {
        let h0 = lg.h0;
        let mut cov = Box::new([0u64; NW]);
        let mut n = 0;
        let start = vec![(0u8, if h0 & 7 == NONE { NOITEM } else { 7 }, h0 >= LOCKED && h0 & 7 != NONE)];
        let mut idx = 0usize;
        const FACT: [usize; 8] = [5040, 720, 120, 24, 6, 2, 1, 1];
        fn rec(lg: &mut Legal, st: &[(u8, u8, bool)], used: u8, depth: usize, idx: &mut usize, cov: &mut Cover, n: &mut u32) {
            let placed = lg.plan.placed;
            if st.iter().any(|&(m, _, _)| m == placed) {
                for i in *idx..*idx + FACT[depth] { cov[i >> 6] |= 1 << (i & 63) }
                *n += FACT[depth] as u32;
                *idx += FACT[depth];
                return;
            }
            if st.is_empty() || depth == 7 { *idx += FACT[depth]; return }
            for c in 0..7u8 {
                if used >> c & 1 != 0 { continue }
                let mut next: Vec<(u8, u8, bool)> = Vec::with_capacity(st.len() * 2);
                for &(m, h, lk) in st {
                    if placed >> c & 1 != 0 && m >> c & 1 == 0 && lg.ok(m, c) { next.push((m | 1 << c, h, false)) }
                    if h == NOITEM { next.push((m, c, true)) }
                    else if (!lk || item_kind(h, lg.h0) == c) && placed >> h & 1 != 0 && lg.ok(m, h) { next.push((m | 1 << h, c, false)) }
                }
                next.sort_unstable();
                next.dedup();
                rec(lg, &next, used | 1 << c, depth + 1, idx, cov, n);
            }
        }
        rec(lg, &start, 0, 0, &mut idx, &mut cov, &mut n);
        (cov, n)
    }

    /// Can this one order carry out the plan? With `path`, the actions are returned: (item placed or NOITEM for a hold
    /// into the empty hold, board after it).
    pub fn run_order(&mut self, plan: &Plan, base: &Board, h0: u8, order: &[u8; 7], path: Option<&mut Vec<(u8, Board)>>) -> bool {
        let mut lg = Legal { plan, base: *base, h0, memo: [[-1; 8]; 256], kids: Vec::new() };
        Self::run_order_lg(&mut lg, order, path)
    }
    fn run_order_lg(lg: &mut Legal, order: &[u8; 7], path: Option<&mut Vec<(u8, Board)>>) -> bool {
        let (plan, base, h0) = (lg.plan, lg.base, lg.h0);
        let base = &base;
        let any = plan.left == 255;
        let start = (0u8, if h0 & 7 == NONE { NOITEM } else { 7 }, h0 >= LOCKED && h0 & 7 != NONE);
        fn rec(lg: &mut Legal, any: bool, st: (u8, u8, bool), order: &[u8; 7], depth: usize, acts: &mut Vec<u8>) -> bool {
            let p = lg.plan;
            let (m, h, lk) = st;
            if any && m == p.placed { return true }
            if depth == 7 { return !any && m == p.placed && h == p.left && lk == p.end_locked }
            let c = order[depth];
            if p.placed >> c & 1 != 0 && lg.ok(m, c) {
                acts.push(c);
                if rec(lg, any, (m | 1 << c, h, false), order, depth + 1, acts) { return true }
                acts.pop();
            }
            if h == NOITEM {
                acts.push(NOITEM);
                if rec(lg, any, (m, c, true), order, depth + 1, acts) { return true }
                acts.pop();
            } else if (!lk || item_kind(h, lg.h0) == c) && p.placed >> h & 1 != 0 && lg.ok(m, h) {
                acts.push(h);
                if rec(lg, any, (m | 1 << h, c, false), order, depth + 1, acts) { return true }
                acts.pop();
            }
            false
        }
        let mut acts = Vec::new();
        let ok = rec(lg, any, start, order, 0, &mut acts);
        if let (true, Some(out)) = (ok, path) {
            let mut m = 0u8;
            for &a in &acts {
                if a != NOITEM { m |= 1 << a }
                out.push((a, plan.board_of(base, m).unwrap()));
            }
        }
        ok
    }

    /// Value 1 for (board, hold, n) whatever the queue is, by the lazy-reveal prover (abstract state without a queue).
    fn oracle(&mut self, b: &Board, h0: u8, n: u32) -> bool {
        if n > self.lazy_n { return false }
        let budget = self.lazy_nodes[(n as usize - 1).min(4)];
        if budget == 0 { return false }
        let wd = self.sv.width;
        let mut ok = false;
        let merge = std::mem::replace(&mut self.sv.merge, false);
        self.sv.deadline = self.deadline;
        self.sv.limit = self.sv.st.nodes + self.sv.st.det + budget;
        self.sv.aborted = false;
        for (i, &(k, w)) in [(1usize, 1u8), (1, 2), (1, 3), (2, 2)].iter().enumerate() {
            self.sv.lstage = i as u8;
            self.sv.width = w;
            ok = self.sv.lprove(b, h0, n, &[], 127, k, 0);
            if ok || self.sv.aborted { break }
        }
        self.sv.width = wd;
        self.sv.merge = merge;
        self.sv.limit = u64::MAX;
        self.sv.aborted = false;
        self.st.oracle += 1;
        self.st.oracle_ok += ok as u64;
        ok
    }

    /// Lower bound of V_n(board, hold) over the orders in `subset` (None = all 5040, memoized). `mass` = probability of
    /// reaching this node from the root: subtrees are only opened for at least `theta` of absolute probability.
    pub fn eval(&mut self, b: &Board, h0: u8, n: u32, depth: usize, subset: Option<&Cover>, mass: f64) -> f64 {
        if n == 0 { return 1. }
        let key = (*b, h0, n as u8);
        let goal = 1. - self.tol as f32;
        if subset.is_none() {
            if let Some(m) = self.memo.get(&key) {
                if m.lo >= goal || (m.done && m.mass as f64 >= mass / self.theta * 0.999 * (1 + self.level) as f64) { self.st.hits += 1; return m.lo as f64 }
            }
        }
        self.tick();
        if self.aborted || depth > n as usize + 2 { return 0. }
        let tb = std::time::Instant::now();
        // with hints: the lazy prover is only asked where it succeeded before
        let ask = self.hints.get(&key).is_none_or(|h| h.0);
        let orc = ask && subset.is_none() && !self.memo.contains_key(&key) && !self.no_oracle.contains(&key) && self.oracle(b, h0, n);
        self.st.t_oracle += tb.elapsed().as_secs_f64();
        if orc {
            self.memo.insert(key, Memo { lo: 1., done: true, mass: f32::MAX, lazy: true, plans: Vec::new() });
            return 1.;
        }
        if subset.is_none() { self.no_oracle.insert(key); }
        self.tick();
        if self.aborted { return 0. }
        self.st.evals += 1;
        let all = {
            let mut a = [!0u64; NW];
            a[NW - 1] = (1u64 << (NP - 64 * (NW - 1))) - 1;
            a
        };
        let sub: Cover = subset.copied().unwrap_or(all);
        let total: u32 = sub.iter().map(|v| v.count_ones()).sum();
        if total == 0 { return 0. }
        let mut best = vec![0f32; NP];
        let mut open = sub;         // orders whose value is still below 1 - tol
        let mut plans: Vec<Plan> = Vec::new();
        let mut used: Vec<bool> = Vec::new();
        let mut stored: Vec<(Plan, f32)> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut kids = 0usize;
        let mut sched: Vec<(usize, usize)> = self.sched.iter().copied().take(self.level + 2).collect();
        let hinted: Vec<Plan> = self.hints.get(&key).map_or(Vec::new(), |h| h.1.clone());
        if !hinted.is_empty() { sched.insert(0, (0, 0)) }
        let max_kids = self.max_kids.min(4 << self.level);
        'rounds: for (round, &(beam, seeds)) in sched.iter().enumerate() {
            let idxs: Vec<usize> = (0..NP).filter(|i| open[i >> 6] >> (i & 63) & 1 != 0).collect();
            if idxs.is_empty() { break }
            if (idxs.len() as f64) * mass < self.theta * total as f64 { break }
            let k = seeds.min(idxs.len());
            let from = plans.len();
            self.beam = beam;
            self.keep = (beam * self.keep_pct / 100).max(16);
            let tb = std::time::Instant::now();
            if beam == 0 { plans.extend(hinted.iter().cloned()) }
            for s in 0..k {
                let o = self.perms[idxs[(s * idxs.len() / k + round * 7919) % idxs.len()]];
                self.beam_plans(b, h0, n, &o, &mut plans, &mut seen);
                self.tick();
                if self.aborted { break }
            }
            self.st.t_beam += tb.elapsed().as_secs_f64();
            let tb = std::time::Instant::now();
            // cheap filter: a plan that carries out none of a few open orders is not worth the full count
            let probe: Vec<[u8; 7]> = (0..idxs.len().min(20)).map(|j| self.perms[idxs[(j * idxs.len() / idxs.len().min(20) + 13 * round) % idxs.len()]]).collect();
            let mut keep: Vec<Plan> = Vec::new();
            for mut p in plans.drain(from..).collect::<Vec<_>>() {
                let (c, nc) = {
                    let mut lg = Legal { plan: &p, base: *b, h0, memo: [[-1; 8]; 256], kids: Vec::new() };
                    if !probe.iter().any(|o| Self::run_order_lg(&mut lg, o, None)) { continue }
                    if p.left == 255 { Self::cover_any_lg(&mut lg) } else { Self::cover_lg(&mut lg) }
                };
                self.st.covers += 1;
                p.cover = c;
                p.ncover = nc;
                keep.push(p);
            }
            for p in keep { plans.push(p); used.push(false) }
            self.st.t_cover += tb.elapsed().as_secs_f64();
            loop {
                // free plans first (value known), then the largest expected improvement: sum over the open orders
                // the plan covers of (estimate of the child's value - value the order already has)
                let mut pick: Option<(usize, f32, bool, u32)> = None;
                for (i, p) in plans.iter().enumerate() {
                    if used[i] { continue }
                    let gain: u32 = (0..NW).map(|w| (p.cover[w] & open[w]).count_ones()).sum();
                    if gain == 0 { continue }
                    let known = if p.end_n == 0 { Some((1f32, true)) } else { self.memo.get(&(p.end_b, p.end_h, p.end_n as u8)).map(|m| (m.lo, m.done)) };
                    let free = known.is_some_and(|k| k.0 >= goal);
                    let est = match known {
                        Some((lo, true)) => lo,
                        Some((lo, false)) => lo.max(1. / (1. + (-p.score * self.prior_scale).exp())),
                        None => 1. / (1. + (-p.score * self.prior_scale).exp()),
                    };
                    let mut ei = 0f32;
                    for w in 0..NW {
                        let mut m = p.cover[w] & open[w];
                        while m != 0 {
                            let j = w * 64 + m.trailing_zeros() as usize;
                            m &= m - 1;
                            ei += (est - best[j]).max(0.);
                        }
                    }
                    if ei <= 0. { continue }
                    let better = match pick { None => true, Some((_, e, f, _)) => (free, ei) > (f, e) };
                    if better { pick = Some((i, ei, free, gain)) }
                }
                let Some((i, ei, free, gain)) = pick else { break };
                let cm = mass * gain as f64 / total as f64;
                if !free {
                    // not worth a new subtree for a sliver of probability
                    if kids >= max_kids || mass * (ei as f64) / (total as f64) < self.theta { break }
                    kids += 1;
                }
                used[i] = true;
                let (eb, eh, en) = (plans[i].end_b, plans[i].end_h, plans[i].end_n);
                let v = if en == 0 { 1. } else { self.eval(&eb, eh, en, depth + 1, None, cm) } as f32;
                if self.verbose > depth as u32 {
                    eprintln!("{}n{} r{} plan cover {} gain {} -> n{} value {:.4}", "  ".repeat(depth), n, round, plans[i].ncover, gain, en, v);
                }
                let mut useful = false;
                for w in 0..NW {
                    let mut m = plans[i].cover[w] & sub[w];
                    while m != 0 {
                        let j = w * 64 + m.trailing_zeros() as usize;
                        m &= m - 1;
                        if v > best[j] { best[j] = v; useful = true }
                        if v >= goal { open[w] &= !(1u64 << (j & 63)) }
                    }
                }
                if useful { stored.push((plans[i].clone(), v)) }
                if self.aborted { break 'rounds }
            }
        }
        let sum: f64 = (0..NP).filter(|i| sub[i >> 6] >> (i & 63) & 1 != 0).map(|i| best[i] as f64).sum();
        let lo = sum / total as f64;
        if subset.is_none() {
            let done = !self.aborted;
            let e = self.memo.entry(key).or_insert(Memo { lo: 0., done: false, mass: 0., lazy: false, plans: Vec::new() });
            if lo as f32 >= e.lo {
                e.lo = lo as f32;
                e.plans = stored;
            }
            if done { e.done = true; e.mass = e.mass.max((mass / self.theta * (1 + self.level) as f64) as f32) }
        } else {
            self.root_plans = stored;
        }
        lo
    }

    /// Lower bound of P_n of a real state. The pieces of the current bag that are visible are placed first by a fixed
    /// sequence (several candidates); then the next bag starts with the orders that agree with the visible queue.
    pub fn root(&mut self, s: &State, n: u32, cands: usize) -> (f64, Option<RootCert>) {
        let r = s.bag.count_ones() as usize;
        let distinct = |v: &[u8]| v.iter().enumerate().all(|(i, p)| !v[..i].contains(p) && s.bag >> p & 1 == 0);
        // Pieces to place before the next bag starts, and the pieces of that bag that are already visible.
        // Normal case: the visible queue is a run of the piece stream, so with r pieces left in the bag the last 7 - r
        // visible pieces open that bag. After a hold swap the current piece w[0] comes from the hold instead; the same
        // rule still holds for r >= 2. With r = 1 the queue then shows pieces 2..6 of the bag (its first piece is the
        // one that went into hold), the 7th is known, and the next bag starts only after all of them.
        let mut seq: Vec<u8> = Vec::new();
        let known: Vec<u8>;
        if s.bag == 127 {
            seq.extend_from_slice(&s.w);
            known = Vec::new();
        } else if distinct(&s.w[r - 1..]) {
            seq.extend_from_slice(&s.w[..r - 1]);
            known = s.w[r - 1..].to_vec();
        } else if r == 1 && distinct(&s.w[1..]) {
            seq.extend_from_slice(&s.w);
            seq.push(s.bag.trailing_zeros() as u8);
            known = Vec::new();
        } else {
            // a queue this code has no model for: no claim
            return (0., None);
        }
        let a = seq.len();
        let mut sub = [0u64; NW];
        for (i, p) in self.perms.iter().enumerate() {
            if p[..known.len()] == known[..] { sub[i >> 6] |= 1 << (i & 63) }
        }
        // beam over the prefix
        #[derive(Clone)]
        struct Node { b: Board, h: u8, n: u32, s: f32, path: Vec<(Board, u8, u32)> }
        let (merge, from, wd) = (self.sv.merge, self.sv.net_from, self.sv.width);
        self.sv.merge = false;
        self.sv.net_from = 0;
        self.sv.width = FULL;
        let mut cur = vec![Node { b: s.b, h: s.hold, n, s: 0., path: Vec::new() }];
        for j in 0..a {
            let mut next: Vec<Node> = Vec::new();
            let mut dup = std::collections::HashSet::new();
            for nd in &cur {
                if nd.n == 0 { next.push(nd.clone()); continue }
                for m in self.sv.moves(&nd.b, nd.h, nd.n, seq[j], &seq[j + 1..(j + 6).min(a)], s.bag) {
                    if dup.insert((m.b, m.h, m.n)) {
                        let mut path = nd.path.clone();
                        path.push((m.b, m.h, m.n));
                        next.push(Node { b: m.b, h: m.h, n: m.n, s: m.s, path });
                    }
                }
            }
            next.sort_by(|x, y| y.s.total_cmp(&x.s));
            next.truncate(self.root_beam);
            cur = next;
        }
        self.sv.merge = merge;
        self.sv.net_from = from;
        self.sv.width = wd;
        let mut best: (f64, Option<RootCert>) = (0., None);
        let mut order: Vec<usize> = (0..cur.len().min(cands)).collect();
        if let Some(hr) = self.hint_root {
            if let Some(j) = cur.iter().position(|nd| (nd.b, nd.h, nd.n) == hr) { order.retain(|&x| x != j); order.insert(0, j) }
        }
        let thetas = self.thetas.clone();
        for (pass, &th) in thetas.iter().enumerate() {
            self.theta = th;
            self.level = pass;
            let mut vals: Vec<(f64, usize)> = Vec::new();
            for &i in order.iter().take(if pass == 0 { cands } else { 1 }) {
                let nd = &cur[i];
                let lo = if nd.n == 0 { 1. } else { self.eval(&nd.b, nd.h, nd.n, 0, Some(&sub), 1.) };
                if self.verbose > 0 { eprintln!("pass {pass} theta {th} root candidate {i} score {:.2} n{} -> {:.5}", nd.s, nd.n, lo) }
                vals.push((lo, i));
                if lo > best.0 || best.1.is_none() {
                    best = (lo, Some(RootCert { prefix: nd.path.clone(), plans: std::mem::take(&mut self.root_plans), b: nd.b, h: nd.h, n: nd.n, lazy: false }));
                }
                if lo >= 1. - self.tol || self.aborted { break }
            }
            self.passes = pass as u32 + 1;
            if best.0 >= 1. - self.tol || self.aborted { break }
            vals.sort_by(|x, y| y.0.total_cmp(&x.0));
            order = vals.iter().map(|x| x.1).collect();
        }
        best
    }
}

/// What the certificate policy needs at the root: the fixed moves of the prefix and the plans of the first bag.
pub struct RootCert {
    pub prefix: Vec<(Board, u8, u32)>,
    pub plans: Vec<(Plan, f32)>,
    pub b: Board,
    pub h: u8,
    pub n: u32,
    /// The state after the prefix is covered by a lazy-reveal proof (no plans).
    pub lazy: bool,
}

// ------------------------------------------- playing a certificate (self-check) -------------------------------------------
pub struct Rng(pub u64);
impl Rng {
    fn next(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (((z ^ (z >> 31)) >> 32) * n as u64 >> 32) as u32
    }
    fn draw(&mut self, bag: u8) -> u8 {
        let k = self.next(bag.count_ones());
        (0..7u8).filter(|p| bag >> p & 1 != 0).nth(k as usize).unwrap()
    }
}

#[derive(PartialEq, Eq, Debug, Clone, Copy)]
pub enum Outcome { Win, Loss, Illegal, LostProof }

/// One step of the real game, checked with the move generator only. Returns the number of T-spins (0 or 1).
fn step(s: &mut State, nb: &Board, nh: u8, rng: &mut Rng) -> Option<u32> {
    let c = s.w[0];
    let unlocked = if s.hold >= LOCKED { s.hold - LOCKED } else { s.hold };
    let mut kids = Vec::new();
    let t;
    if s.hold == NONE && nh == c + LOCKED && *nb == s.b {
        t = 0;
    } else if nh == unlocked {
        expand(&s.b, c as usize, &mut kids);
        if !kids.contains(nb) { return None }
        t = (c == T) as u32;
    } else if nh == c && s.hold < NONE {
        expand(&s.b, s.hold as usize, &mut kids);
        if !kids.contains(nb) { return None }
        t = (s.hold == T) as u32;
    } else {
        return None;
    }
    let p = rng.draw(s.bag);
    let mut w = [p; 6];
    w[..5].copy_from_slice(&s.w[1..]);
    *s = State { b: *nb, hold: nh, w, bag: bag_after(s.bag, p) };
    Some(t)
}

impl<'a, 'b> Bag<'a, 'b> {
    /// Plays the lazy-reveal proof of (board, hold, n) with an unknown queue from the real state.
    fn play_lazy(&mut self, s: &mut State, mut n: u32, rng: &mut Rng) -> Outcome {
        let merge = std::mem::replace(&mut self.sv.merge, false);
        let mut l = 0usize;
        let mut bag = if s.bag.count_ones() == 1 { 127 } else { return Outcome::LostProof };
        let r = loop {
            if n == 0 { break Outcome::Win }
            let w = s.w;
            let proven = |sv: &Solver, b: &Board, h: u8, n: u32, w: &[u8], bag: u8| sv.lt.get(&Solver::lkey(b, h, n, w, bag)) == 255;
            if !proven(self.sv, &s.b, s.hold, n, &w[..l], bag) {
                // the table may have lost the entry: prove again
                self.sv.deadline = None;
                self.sv.limit = u64::MAX;
                self.sv.aborted = false;
                let mut ok = false;
                // wider stages than the oracle used: the original proof may have leaned on entries of other proofs
                for (i, &(k, wd)) in [(1usize, 1u8), (1, 2), (1, 3), (2, 2), (1, 5), (2, 3), (2, 5), (1, 8), (3, 5), (6, 5)].iter().enumerate() {
                    self.sv.lstage = i as u8;
                    self.sv.width = wd;
                    ok = self.sv.lprove(&s.b, s.hold, n, &w[..l], bag, k, 0);
                    if ok { break }
                }
                self.sv.width = FULL;
                if !ok { break Outcome::LostProof }
            }
            let mut mv: Option<(Board, u8, u32)> = None;
            if l >= 1 {
                self.sv.width = FULL;
                let ms = self.sv.moves(&s.b, s.hold, n, w[0], &w[1..l], bag);
                for m in &ms {
                    if m.n == 0 || proven(self.sv, &m.b, m.h, m.n, &w[1..l], bag) { mv = Some((m.b, m.h, m.n)); break }
                }
                if mv.is_none() && self.sv.det(&s.b, s.hold, n, &w[..l]) {
                    for m in &ms {
                        if self.sv.det(&m.b, m.h, m.n, &w[1..l]) { mv = Some((m.b, m.h, m.n)); break }
                    }
                }
            }
            match mv {
                Some((nb, nh, nn)) => {
                    let Some(t) = step(s, &nb, nh, rng) else { break Outcome::Illegal };
                    if n - t != nn { break Outcome::Illegal }
                    n = nn;
                    l -= 1;
                }
                None => {
                    if l == 6 { break Outcome::LostProof }
                    bag = bag_after(bag, w[l]);
                    l += 1;
                }
            }
        };
        self.sv.merge = merge;
        r
    }

    /// Plays the certificate policy for one random game.
    pub fn play(&mut self, s0: &State, n0: u32, cert: &RootCert, rng: &mut Rng) -> Outcome {
        let mut s = *s0;
        let mut n = n0;
        for &(nb, nh, nn) in &cert.prefix {
            let Some(t) = step(&mut s, &nb, nh, rng) else { return Outcome::Illegal };
            if n - t != nn { return Outcome::Illegal }
            n = nn;
        }
        if n == 0 { return Outcome::Win }
        if s.b != cert.b || s.hold != cert.h || n != cert.n { return Outcome::Illegal }
        if cert.lazy { return self.play_lazy(&mut s, n, rng) }
        let mut plans: Vec<(Plan, f32)> = cert.plans.clone();
        loop {
            if s.bag.count_ones() != 1 { return Outcome::Illegal }
            let mut order = [0u8; 7];
            order[..6].copy_from_slice(&s.w);
            order[6] = s.bag.trailing_zeros() as u8;
            let idx = self.perms.iter().position(|p| *p == order).unwrap();
            let mut pick: Option<usize> = None;
            for (i, (p, v)) in plans.iter().enumerate() {
                if p.cover[idx >> 6] >> (idx & 63) & 1 != 0 && pick.is_none_or(|j| *v > plans[j].1) { pick = Some(i) }
            }
            let Some(i) = pick else { return Outcome::Loss };
            let plan = plans[i].0.clone();
            let (b0, h0) = (s.b, s.hold);
            let mut path = Vec::new();
            if !self.run_order(&plan, &b0, h0, &order, Some(&mut path)) { return Outcome::Illegal }
            let mut hold_item = if h0 & 7 == NONE { NOITEM } else { 7 };
            for (j, &(act, nb)) in path.iter().enumerate() {
                let c = order[j];
                let nh = if act == NOITEM { hold_item = c; c + LOCKED } else if act == c { if s.hold >= LOCKED { s.hold - LOCKED } else { s.hold } } else {
                    // the held item is placed; with the same kind in hold this is the current piece at that place
                    let same = item_kind(hold_item, h0) == c;
                    hold_item = c;
                    if same { if s.hold >= LOCKED { s.hold - LOCKED } else { s.hold } } else { c }
                };
                let Some(t) = step(&mut s, &nb, nh, rng) else { return Outcome::Illegal };
                n -= t.min(n);
            }
            if plan.left == 255 { return if n == 0 { Outcome::Win } else { Outcome::Illegal } }
            if n != plan.end_n || s.b != plan.end_b || s.hold != plan.end_h { return Outcome::Illegal }
            if n == 0 { return Outcome::Win }
            let Some((lazy, next)) = self.lookup(&(s.b, s.hold, n as u8)) else { return Outcome::Loss };
            if lazy { return self.play_lazy(&mut s, n, rng) }
            plans = next;
        }
    }
}

// ------------------------------------------------- precomputed table -------------------------------------------------
pub fn mirror_board(b: &Board) -> Board { std::array::from_fn(|x| b[9 - x]) }
/// Pieces: 0 I, 1 J, 2 L, 3 O, 4 S, 5 T, 6 Z.
pub fn mirror_piece(p: u8) -> u8 { (match p & 7 { 1 => 2, 2 => 1, 4 => 6, 6 => 4, q => q }) | (p & 8) }

fn put<T: Copy>(out: &mut Vec<u8>, v: &T) {
    out.extend_from_slice(unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) });
}
fn get<T: Copy>(d: &[u8], at: &mut usize) -> T {
    let v = unsafe { std::ptr::read_unaligned(d[*at..].as_ptr() as *const T) };
    *at += std::mem::size_of::<T>();
    v
}

impl<'a, 'b> Bag<'a, 'b> {
    /// Certificate of V_n(board, hold) for all orders, with passes of decreasing theta until the time is over.
    pub fn solve_node(&mut self, b: &Board, h: u8, n: u32, secs: f64) -> f64 {
        self.deadline = Some(std::time::Instant::now() + std::time::Duration::from_secs_f64(secs));
        self.aborted = false;
        let mut lo = 0f64;
        let thetas = self.thetas.clone();
        for (pass, &th) in thetas.iter().enumerate() {
            self.theta = th;
            self.level = pass;
            lo = lo.max(self.eval(b, h, n, 0, None, 1.));
            if lo >= 1. - self.tol || self.aborted { break }
        }
        self.aborted = false;
        self.deadline = None;
        lo.max(self.memo.get(&(*b, h, n as u8)).map_or(0., |m| m.lo as f64))
    }

    /// Full table (with the plans, so that the policy can be replayed from the file alone).
    pub fn save(&self, path: &str) {
        let mut o: Vec<u8> = Vec::new();
        o.extend_from_slice(b"PTF1");
        put(&mut o, &(self.memo.len() as u32));
        for (k, m) in &self.memo {
            put(&mut o, &to_rows(&k.0));
            o.push(k.1);
            o.push(k.2);
            put(&mut o, &m.lo);
            o.push(m.lazy as u8);
            put(&mut o, &(m.plans.len() as u16));
            for (p, v) in &m.plans {
                put(&mut o, &p.cells);
                put(&mut o, &p.clear);
                o.extend_from_slice(&[p.placed, p.left, p.end_locked as u8, p.end_h, p.end_n as u8]);
                put(&mut o, &to_rows(&p.end_b));
                put(&mut o, v);
                put(&mut o, &*p.cover);
            }
        }
        std::fs::write(path, o).unwrap();
    }
    /// Adds the entries of a file; of two entries with the same key the one with the larger value stays.
    pub fn load(&mut self, path: &str) {
        let d = std::fs::read(path).unwrap();
        assert!(&d[..4] == b"PTF1");
        let mut at = 4;
        let n: u32 = get(&d, &mut at);
        for _ in 0..n {
            let rows: [u16; 20] = get(&d, &mut at);
            let (h, nn): (u8, u8) = (get(&d, &mut at), get(&d, &mut at));
            let lo: f32 = get(&d, &mut at);
            let lazy: u8 = get(&d, &mut at);
            let np: u16 = get(&d, &mut at);
            let mut plans = Vec::with_capacity(np as usize);
            for _ in 0..np {
                let cells: [[u32; 10]; 8] = get(&d, &mut at);
                let clear: [u32; 8] = get(&d, &mut at);
                let f: [u8; 5] = get(&d, &mut at);
                let eb: [u16; 20] = get(&d, &mut at);
                let v: f32 = get(&d, &mut at);
                let cover: Cover = get(&d, &mut at);
                let ncover = cover.iter().map(|x| x.count_ones()).sum();
                plans.push((Plan { cells, clear, placed: f[0], left: f[1], end_locked: f[2] != 0, end_b: from_rows(&eb), end_h: f[3], end_n: f[4] as u32, score: 0., cover: Box::new(cover), ncover }, v));
            }
            let key = (from_rows(&rows), h, nn);
            let better = self.memo.get(&key).is_none_or(|m| lo > m.lo);
            if better { self.memo.insert(key, Memo { lo, done: true, mass: f32::MAX, lazy: lazy != 0, plans }); }
        }
    }

    /// Table entry as (lazy proof, plans with their values); with `use_mirror` also through the mirrored board, in
    /// which case the plans are mirrored back (cells, piece kinds, orders).
    pub fn lookup(&mut self, key: &(Board, u8, u8)) -> Option<(bool, Vec<(Plan, f32)>)> {
        if let Some(m) = self.memo.get(key) { return Some((m.lazy, m.plans.clone())) }
        if !self.use_mirror { return None }
        let mk = (mirror_board(&key.0), mirror_piece(key.1), key.2);
        let m = self.memo.get(&mk)?;
        self.mirror_hits += 1;
        if self.mperm.is_empty() {
            let idx: HashMap<[u8; 7], usize> = self.perms.iter().enumerate().map(|(i, p)| (*p, i)).collect();
            self.mperm = self.perms.iter().map(|p| idx[&p.map(mirror_piece)]).collect();
        }
        let mut out = Vec::with_capacity(m.plans.len());
        for (p, v) in &m.plans {
            let mut q = p.clone();
            // item i of the mirrored plan is the piece kind mirror(i); item 7 (the held piece) stays item 7
            let it = |i: usize| if i == 7 { 7 } else { mirror_piece(i as u8) as usize };
            let mi = |i: u8| if i >= 7 { i } else { mirror_piece(i) };
            for i in 0..8 {
                q.cells[it(i)] = mirror_board(&p.cells[i]);
                q.clear[it(i)] = p.clear[i];
            }
            q.placed = (0..8).fold(0, |a, i| a | (p.placed >> i & 1) << it(i));
            q.left = if p.left == 255 { 255 } else { mi(p.left) };
            q.end_b = mirror_board(&p.end_b);
            q.end_h = mirror_piece(p.end_h);
            let mut c = [0u64; NW];
            for j in 0..NP { if p.cover[j >> 6] >> (j & 63) & 1 != 0 { let k = self.mperm[j]; c[k >> 6] |= 1 << (k & 63) } }
            q.cover = Box::new(c);
            out.push((q, *v));
        }
        Some((m.lazy, out))
    }

    /// Value of every order of the bag for plans from `lookup`.
    pub fn values_of(lazy: bool, plans: &[(Plan, f32)]) -> Vec<f32> {
        if lazy { return vec![1.; NP] }
        let mut best = vec![0f32; NP];
        for (p, v) in plans {
            for w in 0..NW {
                let mut c = p.cover[w];
                while c != 0 {
                    let j = w * 64 + c.trailing_zeros() as usize;
                    c &= c - 1;
                    if *v > best[j] { best[j] = *v }
                }
            }
        }
        best
    }

    /// Value of every order of the bag at a table entry: the best child value among the plans the order can carry out.
    pub fn order_values(&self, key: &(Board, u8, u8)) -> Option<Vec<f32>> {
        let m = self.memo.get(key)?;
        if m.lazy { return Some(vec![1.; NP]) }
        let mut best = vec![0f32; NP];
        for (p, v) in &m.plans {
            for w in 0..NW {
                let mut c = p.cover[w];
                while c != 0 {
                    let j = w * 64 + c.trailing_zeros() as usize;
                    c &= c - 1;
                    if *v > best[j] { best[j] = *v }
                }
            }
        }
        Some(best)
    }

    /// Runtime query: finish the current bag with the visible pieces (beam of `width`) so that the board lands on a
    /// table entry. Lower bound = mean over the orders of the next bag that agree with the visible queue of the
    /// entry's value for that order. Nothing is searched beyond the current bag.
    pub fn query(&mut self, s: &State, n: u32, width: usize) -> (f64, Option<RootCert>, usize) {
        let r = s.bag.count_ones() as usize;
        let a = if s.bag == 127 { 6 } else { r - 1 };
        let known = &s.w[a..];
        if s.bag != 127 && !known.iter().enumerate().all(|(i, p)| !known[..i].contains(p) && s.bag >> p & 1 == 0) { return (0., None, 0) }
        let sub: Vec<usize> = (0..NP).filter(|&i| self.perms[i][..known.len()] == *known).collect();
        #[derive(Clone)]
        struct Node { b: Board, h: u8, n: u32, s: f32, path: Vec<(Board, u8, u32)> }
        let (merge, from, wd) = (self.sv.merge, self.sv.net_from, self.sv.width);
        self.sv.merge = false;
        self.sv.net_from = 0;
        self.sv.width = FULL;
        let mut cur = vec![Node { b: s.b, h: s.hold, n, s: 0., path: Vec::new() }];
        for j in 0..a {
            let mut next: Vec<Node> = Vec::new();
            let mut dup = std::collections::HashSet::new();
            for nd in &cur {
                if nd.n == 0 { next.push(nd.clone()); continue }
                for m in self.sv.moves(&nd.b, nd.h, nd.n, s.w[j], &s.w[j + 1..], s.bag) {
                    if dup.insert((m.b, m.h, m.n)) {
                        let mut path = nd.path.clone();
                        path.push((m.b, m.h, m.n));
                        next.push(Node { b: m.b, h: m.h, n: m.n, s: m.s, path });
                    }
                }
            }
            next.sort_by(|x, y| y.s.total_cmp(&x.s));
            next.truncate(width);
            cur = next;
        }
        self.sv.merge = merge;
        self.sv.net_from = from;
        self.sv.width = wd;
        let mut best: (f64, Option<RootCert>) = (0., None);
        let mut hits = 0;
        for nd in &cur {
            let (lo, lazy, plans) = if nd.n == 0 { (1., false, Vec::new()) } else {
                let key = (nd.b, nd.h, nd.n as u8);
                let Some((lazy, plans)) = self.lookup(&key) else { continue };
                hits += 1;
                let v = Self::values_of(lazy, &plans);
                (sub.iter().map(|&j| v[j] as f64).sum::<f64>() / sub.len() as f64, lazy, plans)
            };
            if lo > best.0 || best.1.is_none() {
                best = (lo, Some(RootCert { prefix: nd.path.clone(), plans, b: nd.b, h: nd.h, n: nd.n, lazy }));
            }
            if lo >= 1. { break }
        }
        (best.0, best.1, hits)
    }

    /// Slim table for the runtime: "PTB1", u32 count, then per entry 20 x u16 rows (bit x = column x, row 0 = bottom),
    /// u8 hold (0..6 = I J L O S T Z, 7 = none, +8 = stored into the empty hold by the last action), u8 n,
    /// u16 value (floor(V * 65535)), u8 kind: 0 = every order of the next bag has a value >= 0.995,
    /// 1 = a bitmap of 5040 bits follows (630 bytes, bit i = order i in lexicographic order of the piece numbers has a
    /// value >= 0.995). Entries are sorted by (rows, hold, n) as bytes.
    pub fn export(&self, path: &str) -> (usize, usize) {
        let mut recs: Vec<Vec<u8>> = Vec::new();
        let mut maps = 0;
        for k in self.memo.keys() {
            let m = &self.memo[k];
            let v = self.order_values(k).unwrap();
            let mut r: Vec<u8> = Vec::new();
            put(&mut r, &to_rows(&k.0));
            r.push(k.1);
            r.push(k.2);
            put(&mut r, &((m.lo as f64 * 65535.).floor() as u16));
            if v.iter().all(|x| *x >= 0.995) { r.push(0) } else {
                r.push(1);
                maps += 1;
                let mut bits = [0u8; 630];
                for (j, x) in v.iter().enumerate() { if *x >= 0.995 { bits[j >> 3] |= 1 << (j & 7) } }
                r.extend_from_slice(&bits);
            }
            recs.push(r);
        }
        recs.sort();
        let mut o: Vec<u8> = b"PTB1".to_vec();
        put(&mut o, &(recs.len() as u32));
        for r in &recs { o.extend_from_slice(r) }
        std::fs::write(path, &o).unwrap();
        (recs.len(), maps)
    }
}
