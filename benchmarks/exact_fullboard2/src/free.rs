//! Order-free relaxation: a sound upper bound that needs no chance nodes.
//!
//! The pieces arrive in groups (the visible queue, the rest of that bag, then whole bags). The relaxed player may take
//! the pieces of the current group in any order he likes; every piece taken is placed, swapped with the hold or put
//! into the empty hold, exactly as in the game (the one-hold-per-piece lock is dropped). Every real play is such a
//! play: the real order is one of the orders, and what the real player places is always "arrived pieces minus the
//! hold". So if not even this player can make n T-spins, P_n = 0; and
//!     P_n(s) <= max over real moves of mean over the revealed piece of [relaxed player can win from the child]
//! for any number of real plies in front (depth).
use crate::movegen::*;
use crate::solver::*;
use std::collections::HashSet;

pub struct Free {
    fail: HashSet<(Board, u8, u16, u8, u8, u8)>,
    win: HashSet<(Board, u8, u16, u8, u8, u8)>,
    pub nodes: u64,
    pub limit: u64,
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

impl Free {
    pub fn new() -> Self { Free { fail: HashSet::new(), win: HashSet::new(), nodes: 0, limit: 0, aborted: false } }

    /// cnt: pieces of the current group still to take (2 bits per kind); stage 0 = the group is the visible queue and
    /// `rem` (the rest of its bag, 127 = none) comes next; stage 1 = whole bags follow.
    fn dfs(&mut self, b: &Board, hold: u8, mut cnt: u16, mut stage: u8, rem: u8, n: u32) -> bool {
        if n == 0 { return true }
        if cnt == 0 {
            let set = if stage == 0 && rem != 127 { rem } else { 127 };
            for p in 0..7 { if set >> p & 1 != 0 { cnt |= 1 << (2 * p) } }
            stage = 1;
        }
        let key = (*b, hold, cnt, stage, if stage == 0 { rem } else { 0 }, n as u8);
        if self.fail.contains(&key) { return false }
        if self.win.contains(&key) { return true }
        self.nodes += 1;
        if self.nodes > self.limit { self.aborted = true; return false }
        // T-spins first, then tidy boards
        let mut opts: Vec<(i32, Board, u8, u16, u32)> = Vec::new();
        let mut kids = Vec::new();
        for p in 0..7u8 {
            if cnt >> (2 * p) & 3 == 0 { continue }
            let c2 = cnt - (1 << (2 * p));
            kids.clear();
            expand(b, p as usize, &mut kids);
            for k in &kids { opts.push((if p == T { 1 << 20 } else { heur(k) }, *k, hold, c2, n - (p == T) as u32)) }
            if hold == NONE {
                opts.push((heur(b) - 5, *b, p, c2, n));
            } else if hold != p {
                kids.clear();
                expand(b, hold as usize, &mut kids);
                for k in &kids { opts.push((if hold == T { 1 << 20 } else { heur(k) }, *k, p, c2, n - (hold == T) as u32)) }
            }
        }
        opts.sort_unstable_by(|x, y| y.0.cmp(&x.0));
        opts.dedup_by(|x, y| x.1 == y.1 && x.2 == y.2 && x.3 == y.3 && x.4 == y.4);
        for (_, nb, nh, c2, nn) in opts {
            if self.dfs(&nb, nh, c2, stage, rem, nn) { self.win.insert(key); return true }
            if self.aborted { return false }
        }
        self.fail.insert(key);
        false
    }

    /// Visible queue in its real order (current piece or hold, as in the game, without the hold lock), then the
    /// order-free groups. j = pieces of the queue already taken.
    fn dfs_ord(&mut self, b: &Board, hold: u8, seq: &[u8; 6], j: usize, rem: u8, n: u32) -> bool {
        if n == 0 { return true }
        if j == 6 { return self.dfs(b, hold, 0, 0, rem, n) }
        let mut code = 0u16;
        for &p in &seq[j..] { code = code * 7 + p as u16 }
        let key = (*b, hold, code, 2 + j as u8, rem, n as u8);
        if self.fail.contains(&key) { return false }
        if self.win.contains(&key) { return true }
        self.nodes += 1;
        if self.nodes > self.limit { self.aborted = true; return false }
        let c = seq[j];
        let mut opts: Vec<(i32, Board, u8, u32)> = Vec::new();
        let mut kids = Vec::new();
        expand(b, c as usize, &mut kids);
        for k in &kids { opts.push((if c == T { 1 << 20 } else { heur(k) }, *k, hold, n - (c == T) as u32)) }
        if hold == NONE {
            opts.push((heur(b) - 5, *b, c, n));
        } else if hold != c {
            kids.clear();
            expand(b, hold as usize, &mut kids);
            for k in &kids { opts.push((if hold == T { 1 << 20 } else { heur(k) }, *k, c, n - (hold == T) as u32)) }
        }
        opts.sort_unstable_by(|x, y| y.0.cmp(&x.0));
        for (_, nb, nh, nn) in opts {
            if self.dfs_ord(&nb, nh, seq, j + 1, rem, nn) { self.win.insert(key); return true }
            if self.aborted { return false }
        }
        self.fail.insert(key);
        false
    }

    /// Like `possible`, with the visible queue played in its real order. Some(false) proves P_n = 0.
    pub fn possible_ordered(&mut self, s: &State, n: u32, budget: u64) -> Option<bool> {
        self.limit = self.nodes + budget;
        self.aborted = false;
        let r = self.dfs_ord(&s.b, s.hold & 7, &s.w, 0, s.bag, n);
        if self.aborted { None } else { Some(r) }
    }

    /// Some(false): the relaxed player cannot make n T-spins, so P_n = 0. Some(true): he can. None: not decided.
    pub fn possible(&mut self, s: &State, n: u32, budget: u64) -> Option<bool> {
        let mut cnt = 0u16;
        for &p in &s.w { cnt += 1 << (2 * p) }
        self.limit = self.nodes + budget;
        self.aborted = false;
        let r = self.dfs(&s.b, s.hold & 7, cnt, 0, s.bag, n);
        if self.aborted { None } else { Some(r) }
    }

    /// Same for a hand of pieces (2 bits per kind) that may be used in any order, with no piece in hold.
    pub fn possible_set(&mut self, b: &Board, hand: u16, bag: u8, n: u32, budget: u64) -> Option<bool> {
        self.limit = self.nodes + budget;
        self.aborted = false;
        let r = self.dfs(b, NONE, hand, 0, bag, n);
        if self.aborted { None } else { Some(r) }
    }

    /// Upper bound of P_n with `depth` real plies (all moves, all reveals) in front of the relaxation.
    pub fn upper(&mut self, sv: &mut Solver, s: &State, n: u32, depth: u32, budget: u64) -> f64 {
        if n == 0 { return 1. }
        match self.possible(s, n, budget) {
            Some(false) => return 0.,
            _ => {}
        }
        if depth == 0 { return 1. }
        let (merge, wd) = (sv.merge, sv.width);
        sv.merge = false;
        sv.width = FULL;
        let mv = sv.moves(&s.b, s.hold, n, s.w[0], &s.w[1..], s.bag);
        sv.merge = merge;
        sv.width = wd;
        let k = s.bag.count_ones() as f64;
        let mut best = 0f64;
        for m in &mv {
            if m.n == 0 { return 1. }
            let mut sum = 0.;
            let mut left = k;
            for p in 0..7u8 {
                if s.bag >> p & 1 == 0 { continue }
                let mut w = [p; 6];
                w[..5].copy_from_slice(&s.w[1..]);
                let c = State { b: m.b, hold: m.h, w, bag: bag_after(s.bag, p) };
                sum += self.upper(sv, &c, m.n, depth - 1, budget);
                left -= 1.;
                if (sum + left) / k <= best { break }
            }
            best = best.max(sum / k);
            if best >= 1. { break }
        }
        best
    }
}
