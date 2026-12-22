//! T-timing relaxation ("wild non-T pieces"): an upper bound that keeps exactly the randomness that decides tall boards.
//!
//! Pieces that are already visible keep their kind and order. Every piece revealed later is either T (with the true
//! probability: 1 / pieces left in the bag while T is still in it) or a wild piece whose kind the player chooses when he
//! places it. The hold lock is dropped. In the real game the kinds of the non-T pieces are independent of the position
//! of T in the bag, so for every fixed sequence of kinds a real policy is a policy of this game; hence the value W_n of
//! this game is an upper bound of P_n. The chance nodes have two branches instead of seven and the key holds only the
//! pattern of T's, so states merge. With a depth limit the leaf is the static bound `supply`.
use crate::movegen::*;
use crate::solver::*;
use std::collections::HashMap;

pub const WILD: u8 = 7;      // in the queue
const HW: u8 = 9;            // wild piece in hold
const NONT: [u8; 6] = [0, 1, 2, 3, 4, 6];

pub struct Wild {
    memo: HashMap<(Board, u8, u32, u8, u8, u8), (f32, bool)>,
    pub nodes: u64,
    pub limit: u64,
    pub deadline: Option<std::time::Instant>,
    pub aborted: bool,
}

fn heur(b: &Board) -> i32 {
    let (mut holes, mut bump, mut sum, mut prev) = (0, 0, 0, -1i32);
    for x in 0..10 {
        let h = 32 - b[x].leading_zeros() as i32;
        holes += h - b[x].count_ones() as i32;
        if prev >= 0 { bump += (h - prev).abs().min(4) }
        sum += h;
        prev = h;
    }
    -(40 * holes + 10 * bump + sum)
}
fn bagset(cnt: u8, hast: bool) -> u8 {
    let mut g = if hast { 1 << T } else { 0 };
    for i in 0..(cnt - hast as u8) as usize { g |= 1 << NONT[i] }
    g
}

impl Wild {
    pub fn new() -> Self { Wild { memo: HashMap::new(), nodes: 0, limit: u64::MAX, deadline: None, aborted: false } }

    fn value(&mut self, b: &Board, hold: u8, w: &[u8; 6], cnt: u8, hast: bool, n: u32, depth: u32, alpha: f64) -> f64 {
        if n == 0 { return 1. }
        let mut code = 0u32;
        for &p in w { code = code << 3 | p as u32 }
        let key = (*b, hold, code, cnt | (hast as u8) << 3, n as u8, depth as u8);
        if let Some(&(v, exact)) = self.memo.get(&key) { if exact || v as f64 <= alpha { return v as f64 } }
        self.nodes += 1;
        if self.nodes > self.limit || (self.nodes & 0x3FF == 0 && self.deadline.is_some_and(|d| std::time::Instant::now() >= d)) { self.aborted = true }
        if self.aborted { return 1. }
        // static bound: T arrival against the room by cells
        let rm = room(b).map(|v| v.min(100) as i8);
        let sw: [u8; 6] = w.map(|p| if p == WILD { 0 } else { p });
        let sh = if hold == HW { 0 } else { hold };
        let stat = supply(&rm, sh, &sw, Some(bagset(cnt, hast)), n);
        if depth == 0 || stat <= alpha { self.memo.insert(key, (stat as f32, depth == 0)); return stat }
        // options
        let cur = w[0];
        let hc = if cur == WILD { HW } else { cur };
        let mut opts: Vec<(i32, Board, u8, u32)> = Vec::new();
        let mut kids = Vec::new();
        let mut place = |kind: u8, nh: u8, opts: &mut Vec<(i32, Board, u8, u32)>| {
            kids.clear();
            expand(b, kind as usize, &mut kids);
            for k in &kids { opts.push((if kind == T { 1 << 20 } else { heur(k) }, *k, nh, n - (kind == T) as u32)) }
        };
        if cur == WILD { for k in NONT { place(k, hold, &mut opts) } } else { place(cur, hold, &mut opts) }
        if hold == NONE {
            opts.push((heur(b) - 5, *b, hc, n));
        } else if hold == HW {
            for k in NONT { place(k, hc, &mut opts) }
        } else {
            place(hold, hc, &mut opts);
        }
        opts.sort_unstable_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        opts.dedup_by(|x, y| x.1 == y.1 && x.2 == y.2 && x.3 == y.3);
        let mut nw = [0u8; 6];
        nw[..5].copy_from_slice(&w[1..]);
        let pt = if hast { 1. / cnt as f64 } else { 0. };
        let pw = 1. - pt;
        let after = |c: u8, t: bool| if c == 0 { (7u8, true) } else { (c, t) };
        let mut best = 0f64;
        let mut cut = false;
        for (_, nb, nh, nn) in opts {
            if nn == 0 { best = 1.; break }
            let a = best.max(alpha);
            let mut v;
            let mut done = true;
            // The branch without T first, with the T branch counted as 1: if the move is already refuted, the (winning,
            // expensive) T branch is never searched.
            let mut xw = 0.;
            if pw > 0. {
                nw[5] = WILD;
                let (c2, t2) = after(cnt - 1, hast);
                xw = self.value(&nb, nh, &nw, c2, t2, nn, depth - 1, (a - pt) / pw);
                if self.aborted { return 1. }
                if pt + pw * xw <= a { done = false }
            }
            v = pt + pw * xw;
            if done && pt > 0. {
                nw[5] = T;
                let (c2, t2) = after(cnt - 1, false);
                let x = self.value(&nb, nh, &nw, c2, t2, nn, depth - 1, (a - pw * xw) / pt);
                if self.aborted { return 1. }
                v = pt * x + pw * xw;
                if v <= a { done = false }
            }
            if done { best = best.max(v) } else { cut = true }
            if best >= stat - 1e-12 { best = stat; break }
        }
        let v = best.min(stat);
        if !cut || v > alpha { self.memo.insert(key, (v as f32 + 1e-7, true)); v } else {
            let r = v.max(alpha);
            self.memo.insert(key, (r as f32 + 1e-7, false));
            r
        }
    }

    /// Upper bound of P_n by the game with wild pieces, searched to `depth` plies (None = aborted).
    pub fn upper(&mut self, s: &State, n: u32, depth: u32, alpha: f64) -> Option<f64> {
        self.aborted = false;
        let cnt = s.bag.count_ones() as u8;
        let hast = s.bag >> T & 1 != 0;
        let v = self.value(&s.b, s.hold & 7, &s.w, cnt, hast, n, depth, alpha);
        if self.aborted { None } else { Some(v.min(1.)) }
    }
}

/// Largest number of non-T pieces (any kinds, any order) that can be placed on the board without a T-spin, capped at
/// `cap`. None = not decided within the node budget. An upper bound of the pieces the real game can place before the
/// first T-spin, sharper than counting cells.
pub struct Longest {
    memo: HashMap<Board, u8>,
    pub nodes: u64,
    pub limit: u64,
    pub aborted: bool,
}
impl Longest {
    pub fn new() -> Self { Longest { memo: HashMap::new(), nodes: 0, limit: 0, aborted: false } }
    fn rec(&mut self, b: &Board, cap: u8) -> u8 {
        if cap == 0 { return 0 }
        if let Some(&v) = self.memo.get(b) { if v < 100 { return v.min(cap) } else if v - 100 >= cap { return cap } }
        self.nodes += 1;
        if self.nodes > self.limit { self.aborted = true; return cap }
        let mut kids = Vec::new();
        for k in NONT { expand(b, k as usize, &mut kids) }
        kids.sort_unstable_by_key(|k| -heur(k));
        kids.dedup();
        let mut best = 0;
        for k in &kids {
            best = best.max(1 + self.rec(k, cap - 1));
            if self.aborted { return cap }
            if best >= cap { break }
        }
        // exact values are stored as they are, "at least cap" as 100 + cap
        self.memo.insert(*b, if best >= cap { 100 + cap } else { best });
        best.min(cap)
    }
    pub fn run(&mut self, b: &Board, cap: u8, budget: u64) -> Option<u8> {
        self.limit = self.nodes + budget;
        self.aborted = false;
        let v = self.rec(b, cap);
        if self.aborted { None } else { Some(v) }
    }
}
