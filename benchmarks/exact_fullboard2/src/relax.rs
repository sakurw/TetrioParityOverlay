//! Unordered-queue relaxation: an upper bound that keeps the chance structure of the game.
//!
//! The relaxed player may place ANY of the pieces he can see (hold + visible queue) instead of only the current piece
//! or the held one; after every action one new piece is revealed from the bag, as in the game. He may also pass while
//! he has only 6 pieces (the real "store into the empty hold"). Every real policy is a policy of this player (current
//! and hold are among the pieces he may choose, and reveals come at the same moments), so his optimal value W_n is an
//! upper bound of P_n. The state has no order: (board, multiset of pieces, bag set), so different reveal orders meet.
//! Below `depth` plies the value is replaced by the order-free relaxation (0 or 1), which is an upper bound again.
use crate::free::Free;
use crate::movegen::*;
use crate::solver::*;
use std::collections::HashMap;

pub struct Relax {
    memo: HashMap<(Board, u16, u8, u8, u8), f32>,
    pub free: Free,
    pub nodes: u64,
    pub limit: u64,
    pub aborted: bool,
    pub leaf_budget: u64,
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

impl Relax {
    pub fn new() -> Self { Relax { memo: HashMap::new(), free: Free::new(), nodes: 0, limit: u64::MAX, aborted: false, leaf_budget: 800 } }

    /// Upper bound of W_n. av: 2 bits per kind = pieces in hand; bag: set the next reveal is drawn from.
    fn value(&mut self, b: &Board, av: u16, bag: u8, n: u32, d: u32) -> f64 {
        if n == 0 { return 1. }
        let key = (*b, av, bag, n as u8, d as u8);
        if let Some(v) = self.memo.get(&key) { return *v as f64 }
        self.nodes += 1;
        if self.nodes > self.limit { self.aborted = true; return 1. }
        if d == 0 {
            // order-free leaf: the pieces in hand, then the rest of the bag, then whole bags, in any order
            let v = match self.free.possible_set(b, av, bag, n, self.leaf_budget) { Some(false) => 0., _ => 1. };
            self.memo.insert(key, v as f32);
            return v;
        }
        let size: u32 = (0..7).map(|p| (av >> (2 * p) & 3) as u32).sum();
        let mut opts: Vec<(i32, Board, u16, u32)> = Vec::new();
        let mut kids = Vec::new();
        for p in 0..7u8 {
            if av >> (2 * p) & 3 == 0 { continue }
            kids.clear();
            expand(b, p as usize, &mut kids);
            for k in &kids { opts.push((if p == T { 1 << 20 } else { heur(k) }, *k, av - (1 << (2 * p)), n - (p == T) as u32)) }
        }
        if size == 6 { opts.push((heur(b) - 5, *b, av, n)) }
        opts.sort_unstable_by(|x, y| y.0.cmp(&x.0));
        let k = bag.count_ones() as f64;
        let mut best = 0f64;
        for (_, nb, na, nn) in opts {
            if nn == 0 { best = 1.; break }
            let (mut sum, mut left) = (0., k);
            for p in 0..7u8 {
                if bag >> p & 1 == 0 { continue }
                sum += self.value(&nb, na + (1 << (2 * p)), bag_after(bag, p), nn, d - 1);
                left -= 1.;
                if sum + left <= best * k { break }
            }
            if left == 0. { best = best.max(sum / k) }
            if best >= 1. - 1e-12 || self.aborted { break }
        }
        if self.aborted { return 1. }
        self.memo.insert(key, best as f32 + 1e-7);
        best
    }

    pub fn upper(&mut self, s: &State, n: u32, depth: u32, nodes: u64) -> f64 {
        let mut av = 0u16;
        for &p in &s.w { av += 1 << (2 * p) }
        if s.hold & 7 != NONE { av += 1 << (2 * (s.hold & 7)) }
        self.limit = self.nodes + nodes;
        self.aborted = false;
        self.value(&s.b, av, s.bag, n, depth).min(1.)
    }
}
