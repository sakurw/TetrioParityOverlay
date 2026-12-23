//! Upper bounds of P_n from sampled scenario trees. Proof and results: docs/SCENARIO_BOUND_20261223.md.
//!
//!   scenario_bound run <states.bin> <order net> <out.tsv> <n list> <shape> <tail nodes> <s per tree> <trees> <s per state> <seed> [first] [step]   (env BEAM, default 64)
//! shape: children per reveal, for example 0,3,2 = all pieces with their true probability, then 3 samples, then 2, then one piece per
//! reveal to the end. Line: state n tree  tree lo hi  clairvoyant lo hi  leaves  tails open  ms  stopped (1 = time limit of the tree)
//!   scenario_bound check <states.bin> <run.tsv> <shape> <seed> <positions per tree> [first] [step]
//! lo counts what is not decided as failure, hi as success; only the mean of hi is an upper bound. No move is ever left out.
#![allow(dead_code)]
#[path = "../../exact_fullboard2/src/movegen.rs"]
mod movegen;
#[path = "../../exact_fullboard2/src/tables.rs"]
mod tables;
#[path = "../../exact_fullboard2/src/net.rs"]
mod net;
#[path = "../../exact_fullboard2/src/free.rs"]
mod free;
#[path = "../../exact_fullboard2/src/solver.rs"]
mod solver;
use movegen::*;
use solver::*;
use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

pub struct Rng(pub u64);
impl Rng {
    fn next(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (((z ^ (z >> 31)) >> 32) * n as u64 >> 32) as u32
    }
    /// One piece from the bag set, all equally likely: the law of the next reveal given everything seen before.
    fn draw(&mut self, bag: u8) -> u8 {
        let k = self.next(bag.count_ones());
        (0..7u8).filter(|p| bag >> p & 1 != 0).nth(k as usize).unwrap()
    }
}

const LEN: usize = 90; // pieces per leaf; 5 T-spins need at most 7 * 7 of them, a sequence that ends counts as success

/// What the player knows at one moment: the visible window, and which reveals can follow.
struct Info {
    w: [u8; 6],
    kids: Vec<(u32, f64)>, // empty: only one future is left, `seq` = the window and everything after it
    seq: Vec<u8>,
    first_leaf: u32,
    leaves: u32,
}
struct Tree {
    v: Vec<Info>,
    leaf_mass: Vec<f64>,
    leaf_seq: Vec<Vec<u8>>, // from the root window on
}

impl Tree {
    fn grow(&mut self, path: &mut Vec<u8>, bag: u8, shape: &[usize], mass: f64, rng: &mut Rng) -> u32 {
        let id = self.v.len();
        let w: [u8; 6] = path[path.len() - 6..].try_into().unwrap();
        self.v.push(Info { w, kids: vec![], seq: vec![], first_leaf: self.leaf_mass.len() as u32, leaves: 0 });
        match shape.split_first() {
            None => {
                let (mut s, mut g) = (path.clone(), bag);
                while s.len() < LEN { let p = rng.draw(g); s.push(p); g = bag_after(g, p) }
                self.v[id].seq = s[path.len() - 6..].to_vec();
                self.leaf_seq.push(s);
                self.leaf_mass.push(mass);
            }
            Some((&m, rest)) => {
                let k = bag.count_ones() as usize;
                let ps: Vec<u8> = if m == 0 || k == 1 { (0..7).filter(|p| bag >> p & 1 != 0).collect() } else { (0..m).map(|_| rng.draw(bag)).collect() };
                let q = 1. / ps.len() as f64;
                for p in ps {
                    path.push(p);
                    let c = self.grow(path, bag_after(bag, p), rest, mass * q, rng);
                    path.pop();
                    self.v[id].kids.push((c, q));
                }
            }
        }
        self.v[id].leaves = self.leaf_mass.len() as u32 - self.v[id].first_leaf;
        id as u32
    }
}

struct Search<'a, 'b> {
    s: &'b mut Solver<'a>,
    t: Tree,
    tails: HashMap<Key, u8>, // 0 impossible, 1 possible, 2 not decided
    memo: HashMap<(Board, u8, u8, u32), (f64, f64)>,
    depths: Vec<u16>,
    dead: Vec<bool>, // leaves without any solution from the root position, so without one from anywhere below it
    beam: usize,
    bag0: u8, // bag set after the root window
    tail_nodes: u64,
    left: u64,
    nodes: u64,
    end: Instant,
    stopped: bool,
}

/// Pieces that come before the needed T fit (sound: false = impossible). hold may be locked.
fn in_time(room: &[i8; 5], hold: u8, w: &[u8], n: u32) -> bool { supply(room, hold, w, None, n) > 0. }
fn rooms(b: &Board) -> [i8; 5] { room(b).map(|v| v.min(100) as i8) }

impl<'a, 'b> Search<'a, 'b> {
    fn late(&mut self) -> bool {
        self.nodes += 1;
        if self.nodes & 63 == 0 && Instant::now() >= self.end { self.stopped = true }
        self.stopped
    }

    /// Known pieces only: can n T-spins be made? All moves are tried unless one succeeds. 2 = node limit.
    fn tail(&mut self, id: u32, at: usize, b: &Board, hold: u8, n: u32) -> u8 {
        if n == 0 { return 1 }
        let len = self.t.v[id as usize].seq.len();
        if at + 7 > len { return 2 }
        let ky = key(b, hold as u64 | (n as u64) << 4 | (at as u64) << 7 | (id as u64) << 14);
        if let Some(&r) = self.tails.get(&ky) { if r != 2 { return r } }
        if self.left == 0 || self.late() { return 2 }
        self.left -= 1;
        let w: [u8; 6] = self.t.v[id as usize].seq[at..at + 6].try_into().unwrap();
        let mv = self.s.moves(b, hold, n, w[0], &w[1..], 127);
        let mut r = 0;
        if mv.iter().any(|m| m.n == 0) { r = 1 }
        for m in &mv {
            if r == 1 { break }
            if !in_time(&m.room, m.h, &self.t.v[id as usize].seq[at + 1..], m.n) { continue }
            match self.tail(id, at + 1, &m.b, m.h, m.n) { 1 => r = 1, 2 => r = 2, _ => {} }
            if r == 2 && (self.left == 0 || self.stopped) { break }
        }
        self.tails.insert(ky, r);
        r
    }
    fn tail_from(&mut self, id: u32, b: &Board, hold: u8, n: u32) -> (f64, f64) {
        // a short exhaustive search, then the beam (can only find a success), then the long exhaustive search
        for part in [self.tail_nodes / 20, self.tail_nodes] {
            self.left = part;
            match self.tail(id, 0, b, hold, n) { 0 => return (0., 0.), 1 => return (1., 1.), _ => {} }
            if part < self.tail_nodes && self.beam > 0 && self.witness(id, b, hold, n) {
                self.tails.insert(key(b, hold as u64 | (n as u64) << 4 | (id as u64) << 14), 1);
                return (1., 1.)
            }
        }
        (0., 1.)
    }

    /// Beam search by the ordering net over the known pieces. true = these moves make n T-spins; false says nothing.
    fn witness(&mut self, id: u32, b: &Board, hold: u8, n: u32) -> bool {
        let seq = self.t.v[id as usize].seq.clone();
        let known = self.t.leaf_seq[self.t.v[id as usize].first_leaf as usize].clone();
        let d = self.depths.get(id as usize).map_or(0, |&d| d as usize);
        let from = std::mem::replace(&mut self.s.net_from, 0);
        let mut cur = vec![(0f32, *b, hold, n)];
        let mut won = false;
        'steps: for at in 0..seq.len() - 6 {
            let w = &seq[at..at + 6];
            let bag = known[6..d + at + 6].iter().fold(self.bag0, |g, &p| bag_after(g, p));
            let mut next = Vec::new();
            let mut seen = std::collections::HashSet::new();
            for &(_, b, h, n) in &cur {
                for m in self.s.moves(&b, h, n, w[0], &w[1..], bag) {
                    if m.n == 0 { won = true; break 'steps }
                    if in_time(&m.room, m.h, &seq[at + 1..], m.n) && seen.insert((m.b, m.h, m.n)) { next.push((m.s, m.b, m.h, m.n)) }
                }
            }
            if next.is_empty() || self.late() { break }
            next.sort_unstable_by(|x, y| y.0.total_cmp(&x.0));
            next.truncate(self.beam);
            cur = next;
        }
        self.s.net_from = from;
        won
    }

    /// Share of the futures below `id` for which the pieces before the needed T pieces fit: an upper bound of the value.
    fn alive(&self, id: u32, room: &[i8; 5], hold: u8, n: u32, skip: usize) -> f64 {
        if n == 0 { return 1. }
        let v = &self.t.v[id as usize];
        let depth = self.depth(id);
        let (mut a, mut all) = (0., 0.);
        for l in v.first_leaf..v.first_leaf + v.leaves {
            let q = self.t.leaf_mass[l as usize];
            all += q;
            if !self.dead[l as usize] && in_time(room, hold, &self.t.leaf_seq[l as usize][depth + skip..], n) { a += q }
        }
        a / all
    }
    /// Pieces played before the window of `id`.
    fn depth(&self, id: u32) -> usize { self.depths[id as usize] as usize }

    /// Bounds of the best value of the player who knows the tree but not the branch. The upper bound is exact or at most a on return,
    /// unless a tail is undecided or time runs out.
    fn node(&mut self, id: u32, b: &Board, hold: u8, n: u32, a: f64) -> (f64, f64) {
        if n == 0 { return (1., 1.) }
        if self.t.v[id as usize].kids.is_empty() { return self.tail_from(id, b, hold, n) }
        let k = (*b, hold, n as u8, id);
        let (lo0, hi0) = self.memo.get(&k).copied().unwrap_or((0., 1.));
        if hi0 <= a || hi0 - lo0 < 1e-12 { return (lo0, hi0) }
        let cap = hi0.min(self.alive(id, &rooms(b), hold, n, 0));
        if self.late() || cap <= a { return (lo0, cap) }
        let w = self.t.v[id as usize].w;
        let mv = self.s.moves(b, hold, n, w[0], &w[1..], 127);
        let kids = self.t.v[id as usize].kids.clone();
        let (mut lo, mut hi) = (lo0, 0f64);
        for m in &mv {
            if m.n == 0 { lo = 1.; hi = 1.; break }
            // upper bound of the move: what fits, then child by child
            let mut up: Vec<f64> = kids.iter().map(|&(c, _)| self.alive(c, &m.room, m.h, m.n, 0)).collect();
            let mut sum: f64 = kids.iter().zip(&up).map(|(&(_, q), u)| q * u).sum();
            let mut low = 0.;
            let bar = hi.max(a);
            for (i, &(c, q)) in kids.iter().enumerate() {
                if sum <= bar { break }
                if up[i] == 0. { continue }
                let (l, h) = self.node(c, &m.b, m.h, m.n, (bar - (sum - q * up[i])) / q);
                let h = h.min(up[i]);
                sum -= q * (up[i] - h);
                up[i] = h;
                low += q * l;
            }
            lo = lo.max(low.min(sum));
            hi = hi.max(sum);
            if hi >= cap { hi = cap; break }          // nothing can lower it any more
        }
        let r = (lo.min(hi), hi);
        self.memo.insert(k, r);
        r
    }
}

/// The tree value by plain recursion: every move, no bounds, no merging, no order (only the move generator is shared). None = too big.
struct Plain<'t> { t: &'t Tree, memo: HashMap<(Board, u8, u32, u32, u16), f64>, cap: usize }
impl Plain<'_> {
    fn value(&mut self, id: u32, at: u16, b: &Board, h: u8, n: u32) -> Option<f64> {
        if n == 0 { return Some(1.) }
        let v = &self.t.v[id as usize];
        let c = if v.kids.is_empty() { *v.seq.get(at as usize)? } else { v.w[0] };
        let k = (*b, h, n, id, at);
        if let Some(&x) = self.memo.get(&k) { return Some(x) }
        if self.memo.len() >= self.cap { return None }
        let mut to: Vec<(Board, u8, u32)> = vec![];
        let mut put = |p: u8, hold: u8| { let mut o = vec![]; expand(b, p as usize, &mut o); to.extend(o.into_iter().map(|x| (x, hold, n - (p == T) as u32))) };
        put(c, h & 7);
        if h < NONE && h != c { put(h, c) }
        if h == NONE { to.push((*b, c + 8, n)) }
        let mut best = 0f64;
        for (x, h, m) in to {
            let y = if v.kids.is_empty() { self.value(id, at + 1, &x, h, m)? } else {
                let mut y = 0.;
                for &(k, q) in &self.t.v[id as usize].kids { y += q * self.value(k, 0, &x, h, m)? }
                y
            };
            best = best.max(y);
        }
        self.memo.insert(k, best);
        Some(best)
    }
}

/// check <states.bin> <run.tsv> <shape> <seed> <positions per tree> [first] [step]: the trees of a finished run again, by plain recursion.
fn check(a: &[String]) {
    let st = states(&a[0]);
    let shape: Vec<usize> = a[2].split(',').map(|x| x.parse().unwrap()).collect();
    let (seed, cap): (u64, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let (first, step) = (a.get(5).map_or(0, |v| v.parse().unwrap()), a.get(6).map_or(1, |v| v.parse().unwrap()));
    let (mut same, mut wrong, mut big, mut mid, mut below) = (0, 0, 0, 0, 0);
    for line in std::fs::read_to_string(&a[1]).unwrap().lines().skip(first).step_by(step) {
        let f: Vec<f64> = line.split('\t').map(|x| x.parse().unwrap()).collect();
        let (i, n, k) = (f[0] as usize, f[1] as u32, f[2] as u64);
        let mut t = Tree { v: vec![], leaf_mass: vec![], leaf_seq: vec![] };
        t.grow(&mut st[i].w.to_vec(), st[i].bag, &shape, 1., &mut Rng(seed ^ (i as u64) << 40 ^ (n as u64) << 36 ^ k << 4));
        let mut p = Plain { t: &t, memo: HashMap::new(), cap };
        match p.value(0, 0, &st[i].b, st[i].hold, n) {
            None => big += 1,
            Some(v) if v < f[3] - 2e-6 || v > f[4] + 2e-6 => { wrong += 1; println!("WRONG {line} {v}") }
            Some(v) => { same += 1; mid += (v > 0. && v < 1.) as u32; below += (v < f[5] - 2e-6) as u32 }
        }
    }
    println!("{{\"same\": {same}, \"wrong\": {wrong}, \"too_big\": {big}, \"between_0_and_1\": {mid}, \"below_clairvoyant\": {below}}}");
}

fn states(path: &str) -> Vec<State> {
    std::fs::read(path).unwrap().chunks_exact(48).map(|c| {
        let r: Vec<u16> = c[..40].chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect();
        State { b: from_rows(&r), hold: c[40], w: c[41..47].try_into().unwrap(), bag: c[47] }
    }).collect()
}

fn run(a: &[String]) {
    let st = states(&a[0]);
    let (feas, net) = (Feas::new(), net::Net::load(&a[1]));
    let mut out = std::io::BufWriter::new(std::fs::OpenOptions::new().create(true).append(true).open(&a[2]).unwrap());
    let ns: Vec<u32> = a[3].split(',').map(|x| x.parse().unwrap()).collect();
    let shape: Vec<usize> = if a[4] == "-" { vec![] } else { a[4].split(',').map(|x| x.parse().unwrap()).collect() };
    let (tail_nodes, tree_s, trees, state_s, seed): (u64, f64, u64, f64, u64) = (a[5].parse().unwrap(), a[6].parse().unwrap(), a[7].parse().unwrap(), a[8].parse().unwrap(), a[9].parse().unwrap());
    let (first, step) = (a.get(10).map_or(0, |v| v.parse().unwrap()), a.get(11).map_or(1, |v| v.parse().unwrap()));
    let beam: usize = std::env::var("BEAM").map_or(64, |v| v.parse().unwrap());
    let mut sv = Solver::new(1, &feas, Some(&net));
    for i in (first..st.len()).step_by(step) {
        let s = st[i];
        for &n in &ns {
            let start = Instant::now();
            for k in 0..trees {
                if start.elapsed().as_secs_f64() >= state_s { break }
                let mut rng = Rng(seed ^ (i as u64) << 40 ^ (n as u64) << 36 ^ k << 4);
                let mut t = Tree { v: vec![], leaf_mass: vec![], leaf_seq: vec![] };
                t.grow(&mut s.w.to_vec(), s.bag, &shape, 1., &mut rng);
                let now = Instant::now();
                let depths = depths(&t);
                let mut q = Search { s: &mut sv, t, depths, dead: vec![], beam, bag0: s.bag, tails: HashMap::new(), memo: HashMap::new(), tail_nodes, left: 0, nodes: 0, end: now + std::time::Duration::from_secs_f64(tree_s), stopped: false };
                // clairvoyant value of every leaf from the root: same futures, no common decisions
                let (mut cl, mut ch, mut open) = (0., 0., 0);
                for l in 0..q.t.leaf_mass.len() {
                    let id = q.t.v.len() as u32;
                    let seq = q.t.leaf_seq[l].clone();
                    q.t.v.push(Info { w: s.w, kids: vec![], seq, first_leaf: l as u32, leaves: 1 });
                    let (lo, hi) = if in_time(&rooms(&s.b), s.hold, &q.t.leaf_seq[l], n) { q.tail_from(id, &s.b, s.hold, n) } else { (0., 0.) };
                    cl += q.t.leaf_mass[l] * lo;
                    ch += q.t.leaf_mass[l] * hi;
                    q.dead.push(hi == 0.);
                    open += (hi > lo) as u32;
                }
                let clair_ms = now.elapsed().as_millis();
                q.stopped = false;
                q.end = Instant::now() + std::time::Duration::from_secs_f64(tree_s);
                let (lo, hi) = q.node(0, &s.b, s.hold, n, 0.);
                // the tree value is never above the clairvoyant mean of the same leaves
                let hi = hi.min(ch);
                writeln!(out, "{i}\t{n}\t{k}\t{lo:.6}\t{hi:.6}\t{cl:.6}\t{ch:.6}\t{}\t{open}\t{clair_ms}\t{}\t{}", q.t.leaf_mass.len(), now.elapsed().as_millis(), q.stopped as u8).unwrap();
            }
            out.flush().unwrap();
        }
    }
}

fn depths(t: &Tree) -> Vec<u16> {
    let mut d = vec![0u16; t.v.len()];
    for i in 0..t.v.len() { for &(c, _) in &t.v[i].kids { d[c as usize] = d[i] + 1 } }
    d
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(|s| s.as_str()) {
        Some("run") => run(&a[1..]),
        Some("check") => check(&a[1..]),
        _ => eprintln!("commands: run, check"),
    }
}
