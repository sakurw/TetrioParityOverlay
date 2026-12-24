// All T-spins of the visible pieces, completely: an optimised enumerator (bit-board reachability, layers with de-duplication
// over (board, piece flow)). Rules as benchmarks/tspin_audit/truth (TETR.IO SRS+, 180, all-mini+, spawn (3, 20), a cell at
// row >= 20 is a dead end), tables copied from tools/ContinuationRuntime/ContinuationMoveGenerator.cs (TetrioCorrected).
//
//   count <states.tsv> <out.jsonl> <positions in parallel> <max k> <max nodes per layer> <clears 0|1> <t-setup 0|1>
//       Per position and k: distinct (board before the T, T placement) pairs, slots (T cells + lines), first placements,
//       after-boards, each for full T-spins and for all; layer sizes; milliseconds (one thread, with the counting sets).
//   time  <states.tsv> <out.jsonl> <threads per position> <max k> <max nodes per layer> <clears 0|1> <t-setup 0|1> [prune 0|1] [stream 0|1]
//       Completeness only: time until every T-spin with <= k placements is found, one position after the other.
//       prune 1 = drop a board when no row can still be completed by the pieces left (sound; see row_possible).
//       stream 1 = the boards before the last T are tested as they are made, not stored (T-spins de-duplicated instead).
//   time2 <states.tsv> <out.jsonl> <threads> <max k> <max nodes per layer> <clears 0|1> <t-setup 0|1> [profile 0|1] [limit ms] [facts 0|1]   the same with version 2
//       (column boards, reachability on whole planes, the last layer streamed); per k also searches, children, T tests, T searches
//       and with profile 1 the milliseconds (summed over threads) in setup searches, slot tests and T searches; then the
//       (board, piece) pairs one placement before the last T: tested, with a T-spin among the children, with a full one.
//       facts 1 = boards that differ in the facts of their way (HOLD, setup clear, T setup, tuck) are kept apart: the cost of that.
//   units <states.tsv> <out.jsonl> <threads> <max k> <max nodes per layer> <clears 0|1> <t-setup 0|1> <skip 0|1> [limit ms]
//       The result in the player's unit: slot (T rotation, origin, lines) x first placement, full or mini, complete up to k.
//       skip 1 = no T search on a board whose candidate slots are all known for its first placements (same result set).
//   patterns <states.tsv> <out.jsonl> <max k> <max essential pieces> [limit ms]   the target-driven prototype (one thread)
//   slots <states.tsv> <out.jsonl> <threads> <max k> [limit ms]   the slots of the complete enumeration, to compare with
//   bench <states.tsv> <out.json>   cost of each stage on boards three placements deep.
//   res   <states.tsv> <out.jsonl> <max k>      kinds per k as the truth tool writes them (flags as one bit), for the comparison.
// Input lines: index, rows[20], current, hold (7 = none), hold used, next[5], ...
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

type Key = [u64; 4];
const T: usize = 5;
const O: usize = 3;
const CEIL: i32 = 20;

#[derive(Default, Clone, Copy)]
struct Fx(u64);
impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 29)
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.write_u64(*b as u64);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(23) ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    fn write_u16(&mut self, v: u16) {
        self.write_u64(v as u64)
    }
    fn write_u8(&mut self, v: u8) {
        self.write_u64(v as u64)
    }
    fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64)
    }
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64)
    }
}
type Map<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;
type Set<K> = HashSet<K, BuildHasherDefault<Fx>>;

struct Tab {
    cells: [[[(i8, i8); 4]; 4]; 7],
    kicks: Vec<Vec<Vec<(usize, Vec<(i8, i8)>)>>>, // [piece][from][dir] = (to, offsets with the direct test first)
    upgrade: [[Option<(i8, i8)>; 4]; 4],
    canon: [[(usize, i8, i8); 4]; 7], // rotation with the same cells, origin shift
    maxdy: [[i32; 4]; 7],
    t_rows: [[(i32, usize, usize); 3]; 4], // T: per rotation (dy, first dx, width) of each row of the piece; width 0 = none
}

fn tables() -> Tab {
    let spawn: [[(i8, i8); 4]; 7] = [
        [(0, 2), (1, 2), (2, 2), (3, 2)],
        [(0, 2), (0, 1), (1, 1), (2, 1)],
        [(2, 2), (0, 1), (1, 1), (2, 1)],
        [(1, 2), (2, 2), (1, 1), (2, 1)],
        [(1, 2), (2, 2), (0, 1), (1, 1)],
        [(1, 2), (0, 1), (1, 1), (2, 1)],
        [(0, 2), (1, 2), (1, 1), (2, 1)],
    ];
    let mut cells = [[[(0i8, 0i8); 4]; 4]; 7];
    for p in 0..7 {
        for r in 0..4 {
            for i in 0..4 {
                let mut c = spawn[p][i];
                if p != O {
                    for _ in 0..r {
                        c = if p == 0 { (c.1, 3 - c.0) } else { (c.1, 2 - c.0) };
                    }
                }
                cells[p][r][i] = c;
            }
        }
    }
    let jl = |f: usize, t: usize| -> Vec<(i8, i8)> {
        match (f, t) {
            (0, 1) => vec![(-1, 0), (-1, 1), (0, -2), (-1, -2)],
            (1, 0) => vec![(1, 0), (1, -1), (0, 2), (1, 2)],
            (1, 2) => vec![(1, 0), (1, -1), (0, 2), (1, 2)],
            (2, 1) => vec![(-1, 0), (-1, 1), (0, -2), (-1, -2)],
            (2, 3) => vec![(1, 0), (1, 1), (0, -2), (1, -2)],
            (3, 2) => vec![(-1, 0), (-1, -1), (0, 2), (-1, 2)],
            (3, 0) => vec![(-1, 0), (-1, -1), (0, 2), (-1, 2)],
            (0, 3) => vec![(1, 0), (1, 1), (0, -2), (1, -2)],
            (0, 2) => vec![(0, 1), (1, 1), (-1, 1), (1, 0), (-1, 0)],
            (1, 3) => vec![(1, 0), (1, 2), (1, 1), (0, 2), (0, 1)],
            (2, 0) => vec![(0, -1), (-1, -1), (1, -1), (-1, 0), (1, 0)],
            (3, 1) => vec![(-1, 0), (-1, 2), (-1, 1), (0, 2), (0, 1)],
            _ => vec![],
        }
    };
    let ii = |f: usize, t: usize| -> Vec<(i8, i8)> {
        match (f, t) {
            (0, 1) => vec![(1, 0), (-2, 0), (-2, -1), (1, 2)],
            (1, 0) => vec![(-1, 0), (2, 0), (-1, -2), (2, 1)],
            (1, 2) => vec![(-1, 0), (2, 0), (-1, 2), (2, -1)],
            (2, 1) => vec![(-2, 0), (1, 0), (-2, 1), (1, -2)],
            (2, 3) => vec![(2, 0), (-1, 0), (2, 1), (-1, -2)],
            (0, 3) => vec![(-1, 0), (2, 0), (2, -1), (-1, 2)],
            (3, 0) => vec![(1, 0), (-2, 0), (1, -2), (-2, 1)],
            (3, 2) => vec![(1, 0), (-2, 0), (1, 2), (-2, -1)],
            (0, 2) => vec![(0, 1)],
            (1, 3) => vec![(1, 0)],
            (2, 0) => vec![(0, -1)],
            (3, 1) => vec![(-1, 0)],
            _ => vec![],
        }
    };
    let mut kicks = Vec::new();
    for p in 0..7 {
        let mut by_from = Vec::new();
        for r in 0..4usize {
            let mut by_dir = Vec::new();
            for d in [1usize, 3, 2] {
                let to = (r + d) % 4;
                let mut v = vec![(0i8, 0i8)];
                if p != O {
                    v.extend(if p == 0 { ii(r, to) } else { jl(r, to) });
                }
                by_dir.push((to, v));
            }
            by_from.push(by_dir);
        }
        kicks.push(by_from);
    }
    let mut upgrade = [[None; 4]; 4];
    for (f, t, o) in [(0, 1, (-1, -2)), (1, 0, (1, 2)), (1, 2, (1, 2)), (2, 1, (-1, -2)), (2, 3, (1, -2)), (3, 2, (-1, 2)), (3, 0, (-1, 2)), (0, 3, (1, -2)),
        (0, 2, (1, 0)), (1, 3, (0, 2)), (2, 0, (-1, 0)), (3, 1, (0, 2))] {
        upgrade[f][t] = Some(o);
    }
    let mut canon = [[(0usize, 0i8, 0i8); 4]; 7];
    let mut maxdy = [[0i32; 4]; 7];
    for p in 0..7 {
        for r in 0..4 {
            maxdy[p][r] = cells[p][r].iter().map(|c| c.1 as i32).max().unwrap();
            canon[p][r] = (r, 0, 0);
            for c in 0..r {
                let mut a = cells[p][r];
                let mut b = cells[p][c];
                a.sort();
                b.sort();
                let (ox, oy) = (a[0].0 - b[0].0, a[0].1 - b[0].1);
                if (0..4).all(|i| a[i].0 - b[i].0 == ox && a[i].1 - b[i].1 == oy) {
                    canon[p][r] = (c, ox, oy);
                    break;
                }
            }
        }
    }
    let mut t_rows = [[(0i32, 0usize, 0usize); 3]; 4];
    for r in 0..4 {
        for dy in 0..3i8 {
            let xs: Vec<i32> = cells[T][r].iter().filter(|c| c.1 == dy).map(|c| c.0 as i32).collect();
            if !xs.is_empty() {
                t_rows[r][dy as usize] = (dy as i32, *xs.iter().min().unwrap() as usize, xs.len());
            }
        }
    }
    Tab { cells, kicks, upgrade, canon, maxdy, t_rows }
}

#[inline]
fn sh(v: u32, k: i32) -> u32 {
    if k >= 0 {
        v << k
    } else {
        v >> (-k)
    }
}

#[derive(Clone, Copy)]
struct Place {
    r: u8,
    x: i8,
    y: i8,
    spin: u8, // T only: 0 none, 1 mini, 2 full
}

#[derive(Default)]
struct Gen {
    free: [[u32; 16]; 4],
    reach: [[u32; 16]; 4],
    pend: [[u32; 16]; 4],
    spin: [[u32; 16]; 4],
    upg: [[u32; 16]; 4],
    calls: u64,
}

impl Gen {
    /// All grounded placements of piece p below the ceiling; one per cell set.
    fn run(&mut self, tab: &Tab, rows: &[u16; 20], p: usize, out: &mut Vec<Place>) {
        self.calls += 1;
        out.clear();
        let mut empty = [0u32; 10];
        for (c, e) in empty.iter_mut().enumerate() {
            let mut col = 0u32;
            for (y, row) in rows.iter().enumerate() {
                col |= ((*row as u32 >> c) & 1) << y;
            }
            *e = !col & 0x0FFF_FFFF;
        }
        let nr = if p == O { 1 } else { 4 };
        for r in 0..nr {
            for xi in 0..13usize {
                let x = xi as i32 - 2;
                let mut f = 0x7FFF_FFFFu32;
                for &(dx, dy) in &tab.cells[p][r] {
                    let c = x + dx as i32;
                    f &= if (0..10).contains(&c) { empty[c as usize] << (3 - dy as i32) } else { 0 };
                }
                self.free[r][xi] = f;
                self.reach[r][xi] = 0;
                self.pend[r][xi] = 0;
                self.spin[r][xi] = 0;
                self.upg[r][xi] = 0;
            }
        }
        if self.free[0][5] >> 23 & 1 == 0 {
            return;
        }
        self.reach[0][5] = 1 << 23;
        self.pend[0][5] = 1 << 23;
        let is_t = p == T;
        loop {
            let mut any = false;
            for r in 0..nr {
                for xi in 0..13usize {
                    let mut n = self.pend[r][xi];
                    if n == 0 {
                        continue;
                    }
                    any = true;
                    self.pend[r][xi] = 0;
                    loop {
                        let d = (n >> 1) & self.free[r][xi] & !self.reach[r][xi];
                        if d == 0 {
                            break;
                        }
                        self.reach[r][xi] |= d;
                        n |= d;
                    }
                    if xi > 0 {
                        self.add(r, xi - 1, n);
                    }
                    if xi < 12 {
                        self.add(r, xi + 1, n);
                    }
                    if p == O {
                        continue;
                    }
                    for d in 0..3 {
                        let (to, offsets) = &tab.kicks[p][r][d];
                        let to = *to;
                        let mut cand = n;
                        for (a, &(kx, ky)) in offsets.iter().enumerate() {
                            let txi = xi as i32 + kx as i32;
                            if !(0..13).contains(&txi) {
                                continue;
                            }
                            let txi = txi as usize;
                            let land = sh(cand, ky as i32) & self.free[to][txi];
                            if land == 0 {
                                continue;
                            }
                            if is_t {
                                self.spin[to][txi] |= land;
                                if a == 4 && tab.upgrade[r][to] == Some((kx, ky)) {
                                    self.upg[to][txi] |= land;
                                }
                            }
                            self.add(to, txi, land);
                            cand &= !sh(land, -(ky as i32));
                            if cand == 0 {
                                break;
                            }
                        }
                    }
                }
            }
            if !any {
                break;
            }
        }
        // grounded, below the ceiling, one rotation per cell set
        let mut ground = [[0u32; 16]; 4];
        for r in 0..nr {
            let keep = (1u32 << (CEIL + 3 - tab.maxdy[p][r])) - 1;
            for xi in 0..13 {
                ground[r][xi] = self.reach[r][xi] & !(self.free[r][xi] << 1) & keep;
            }
        }
        for r in 0..nr {
            let (cr, ox, oy) = tab.canon[p][r];
            if cr != r {
                for xi in 0..13usize {
                    if ground[r][xi] != 0 {
                        let t = (xi as i32 + ox as i32) as usize;
                        ground[cr][t] |= sh(ground[r][xi], oy as i32);
                        ground[r][xi] = 0;
                    }
                }
            }
        }
        for r in 0..nr {
            for xi in 0..13usize {
                let mut g = ground[r][xi];
                while g != 0 {
                    let b = g.trailing_zeros();
                    g &= g - 1;
                    let (x, y) = (xi as i32 - 2, b as i32 - 3);
                    let mut spin = 0u8;
                    if is_t && self.spin[r][xi] >> b & 1 != 0 {
                        let (px, py) = (x + 1, y + 1);
                        let occ = |cx: i32, cy: i32| -> bool { !(0..10).contains(&cx) || cy < 0 || (cy < 20 && rows[cy as usize] >> cx & 1 != 0) };
                        let (a, bb, c, d) = (occ(px - 1, py + 1), occ(px + 1, py + 1), occ(px - 1, py - 1), occ(px + 1, py - 1));
                        let corners = a as u8 + bb as u8 + c as u8 + d as u8;
                        if corners >= 3 {
                            let (f1, f2) = match r {
                                0 => (a, bb),
                                1 => (bb, d),
                                2 => (c, d),
                                _ => (a, c),
                            };
                            spin = if (f1 && f2) || self.upg[r][xi] >> b & 1 != 0 { 2 } else { 1 };
                        } else {
                            let left = xi > 0 && self.free[r][xi - 1] >> b & 1 != 0;
                            let right = xi < 12 && self.free[r][xi + 1] >> b & 1 != 0;
                            let up = self.free[r][xi] >> (b + 1) & 1 != 0;
                            if !left && !right && !up {
                                spin = 1;
                            }
                        }
                    }
                    out.push(Place { r: r as u8, x: x as i8, y: y as i8, spin });
                }
            }
        }
    }

    #[inline]
    fn add(&mut self, r: usize, xi: usize, bits: u32) {
        let b = bits & self.free[r][xi] & !self.reach[r][xi];
        self.reach[r][xi] |= b;
        self.pend[r][xi] |= b;
    }
}

fn pack(rows: &[u16; 20]) -> Key {
    let mut k = [0u64; 4];
    for (y, r) in rows.iter().enumerate() {
        k[y / 6] |= (*r as u64) << (10 * (y % 6));
    }
    k
}

fn unpack(k: &Key) -> [u16; 20] {
    let mut rows = [0u16; 20];
    for (y, r) in rows.iter_mut().enumerate() {
        *r = (k[y / 6] >> (10 * (y % 6)) & 0x3FF) as u16;
    }
    rows
}

/// Board after the placement and the number of cleared lines; own = the piece's cells alone.
fn apply(tab: &Tab, rows: &[u16; 20], p: usize, pl: &Place) -> ([u16; 20], u8, Key) {
    let mut after = *rows;
    let mut own = [0u16; 20];
    for &(dx, dy) in &tab.cells[p][pl.r as usize] {
        let (x, y) = (pl.x as i32 + dx as i32, (pl.y as i32 + dy as i32) as usize);
        after[y] |= 1 << x;
        own[y] |= 1 << x;
    }
    let mut lines = 0u8;
    let mut out = [0u16; 20];
    let mut k = 0;
    for row in after.iter() {
        if *row == 0x3FF {
            lines += 1;
        } else {
            out[k] = *row;
            k += 1;
        }
    }
    (if lines > 0 { out } else { after }, lines, pack(&own))
}

fn legal(rows: &[u16; 20], cells: &[(i8, i8); 4], x: i32, y: i32) -> bool {
    cells.iter().all(|&(dx, dy)| {
        let (cx, cy) = (x + dx as i32, y + dy as i32);
        (0..10).contains(&cx) && cy >= 0 && (cy >= 20 || rows[cy as usize] >> cx & 1 == 0)
    })
}

/// Necessary for a clearing T-spin: a resting T that fills a row and has three corners or cannot move.
fn slot(tab: &Tab, rows: &[u16; 20]) -> bool {
    let occ = |cx: i32, cy: i32| -> bool { !(0..10).contains(&cx) || cy < 0 || (cy < 20 && rows[cy as usize] >> cx & 1 != 0) };
    for y in 0..20i32 {
        let row = rows[y as usize] as u32;
        if row.count_ones() < 7 {
            continue;
        }
        let missing = !row & 0x3FF;
        let low = missing.trailing_zeros() as i32;
        for r in 0..4 {
            let cells = &tab.cells[T][r];
            for dy in 0..3i8 {
                let (mut mask, mut min) = (0u32, 9i32);
                for c in cells.iter().filter(|c| c.1 == dy) {
                    mask |= 1 << c.0;
                    min = min.min(c.0 as i32);
                }
                if mask == 0 {
                    continue;
                }
                let (x, y0) = (low - min, y - dy as i32);
                if x < -1 || y0 < -1 || sh(mask, x) != missing {
                    continue;
                }
                if !legal(rows, cells, x, y0) || legal(rows, cells, x, y0 - 1) {
                    continue;
                }
                let (px, py) = (x + 1, y0 + 1);
                let corners = occ(px - 1, py + 1) as u8 + occ(px + 1, py + 1) as u8 + occ(px - 1, py - 1) as u8 + occ(px + 1, py - 1) as u8;
                if corners >= 3 || (!legal(rows, cells, x - 1, y0) && !legal(rows, cells, x + 1, y0) && !legal(rows, cells, x, y0 + 1)) {
                    return true;
                }
            }
        }
    }
    false
}

/// Sound: false only when no row can be filled by `setups` more pieces (at most 4 cells each into one row) and the T (at most 3).
fn row_possible(rows: &[u16; 20], setups: u32) -> bool {
    let most = 4 * setups + 3;
    let mut top = 0;
    for (y, r) in rows.iter().enumerate() {
        if *r != 0 {
            top = y + 1;
        }
    }
    // a row above the stack is empty: 10 cells missing; a piece reaches at most 4 rows above the stack per setup
    rows.iter().take((top + 1).min(20)).any(|r| 10 - (r.count_ones()) <= most)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Flow {
    cur: u8,
    hold: u8,
    qi: u8,
    can: bool,
}

impl Flow {
    fn code(&self) -> u16 {
        self.cur as u16 | (self.hold as u16) << 4 | (self.qi as u16) << 8 | (self.can as u16) << 12
    }
    fn from(c: u16) -> Flow {
        Flow { cur: (c & 15) as u8, hold: (c >> 4 & 15) as u8, qi: (c >> 8 & 15) as u8, can: c >> 12 & 1 != 0 }
    }
    fn options(&self, next: &[u8]) -> ([(u8, Flow); 2], usize) {
        let at = |i: usize| -> u8 { if i < next.len() { next[i] } else { 8 } };
        let mut o = [(0u8, *self); 2];
        let mut n = 0;
        let qi = self.qi as usize;
        if self.cur < 7 {
            o[n] = (self.cur, Flow { cur: at(qi), hold: self.hold, qi: (qi + 1).min(15) as u8, can: true });
            n += 1;
        }
        if self.can {
            if self.hold < 7 {
                if self.hold != self.cur {
                    o[n] = (self.hold, Flow { cur: at(qi), hold: self.cur, qi: (qi + 1).min(15) as u8, can: true });
                    n += 1;
                }
            } else if self.hold == 7 && at(qi) < 7 && at(qi) != self.cur {
                o[n] = (at(qi), Flow { cur: at(qi + 1), hold: self.cur, qi: (qi + 2).min(15) as u8, can: true });
                n += 1;
            }
        }
        (o, n)
    }
    fn playable_t(&self, next: &[u8]) -> bool {
        let (o, n) = self.options(next);
        (0..n).any(|i| o[i].0 as usize == T)
    }
    /// Fewest placements from here until a T can be the placed piece (99 = none in sight).
    fn until_t(&self, next: &[u8]) -> u32 {
        if self.cur as usize == T {
            return 1;
        }
        if self.hold as usize == T {
            return if self.can { 1 } else { 2 };
        }
        for i in self.qi as usize..next.len() {
            if next[i] as usize == T {
                let ahead = (i - self.qi as usize) as u32;
                return if self.hold == 7 && self.can && self.cur < 7 { (ahead + 1).max(1) } else { ahead + 2 };
            }
        }
        99
    }
}

struct State {
    index: i64,
    rows: [u16; 20],
    flow: Flow,
    next: Vec<u8>,
}

fn read(path: &str) -> Vec<State> {
    std::fs::read_to_string(path).unwrap().lines().filter(|l| !l.is_empty()).map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        let mut rows = [0u16; 20];
        for (y, v) in f[1].split(',').enumerate() {
            rows[y] = v.parse().unwrap();
        }
        State { index: f[0].parse().unwrap(), rows, flow: Flow { cur: f[2].parse().unwrap(), hold: f[3].parse().unwrap(), qi: 0, can: f[4] == "0" },
            next: f[5].split(',').map(|v| v.parse().unwrap()).collect() }
    }).collect()
}

type Mask = [u64; 4];
fn or(a: &mut Mask, b: &Mask) {
    for i in 0..4 {
        a[i] |= b[i];
    }
}
fn ones(a: &Mask) -> u32 {
    a.iter().map(|v| v.count_ones()).sum()
}

#[derive(Default, Clone)]
struct PerK {
    nodes: usize,         // boards (with flow) before this placement
    boards_t: usize,      // distinct boards on which the T is the next placement
    pairs: [u64; 2],      // (board before the T, T placement): full, mini
    lines: [u64; 6],      // pairs by kind 0 mini single, 1 mini double, 3 single, 4 double, 5 triple
    slots: [usize; 2],    // distinct (T cells, lines): full, all
    slot_first: [u64; 2], // distinct (slot, first placement)
    first: [u32; 2],      // distinct first placements with a T-spin at exactly this k
    after: [usize; 2],    // distinct boards after the T-spin
    cum_slots: [usize; 2],
    cum_first: [u32; 2],
    cum_after: [usize; 2],
    ms: f64,
    gens: u64,
}

/// Complete layers with every counting set; one thread.
fn count(tab: &Tab, s: &State, max_k: usize, cap: usize, clears: bool, tsetup: bool, kinds: Option<&mut Vec<[u8; 6]>>) -> (Vec<PerK>, bool) {
    let clock = Instant::now();
    let mut gen = Gen::default();
    let mut places = Vec::new();
    let mut tplaces = Vec::new();
    let mut layer: Vec<(Key, u16, Mask)> = vec![(pack(&s.rows), s.flow.code(), [0; 4])];
    let mut out = Vec::new();
    let mut cum_slots: [Set<(Key, u8)>; 2] = Default::default();
    let mut cum_after: [Set<Key>; 2] = Default::default();
    let mut cum_first: [Mask; 2] = [[0; 4]; 2];
    let mut complete = true;
    let mut kinds = kinds;
    for k in 1..=max_k {
        let mut pk = PerK { nodes: layer.len(), ..Default::default() };
        // ---- T-spins with the T as placement k: once per distinct board
        let mut boards: Map<Key, Mask> = Map::default();
        for (key, flow, first) in &layer {
            if Flow::from(*flow).playable_t(&s.next) {
                or(boards.entry(*key).or_insert([0; 4]), first);
            }
        }
        pk.boards_t = boards.len();
        let mut slots: [Map<(Key, u8), Mask>; 2] = Default::default();
        let mut after: [Set<Key>; 2] = Default::default();
        let mut firsts: [Mask; 2] = [[0; 4]; 2];
        let mut kind_seen = [0u8; 6];
        for (key, first) in &boards {
            let rows = unpack(key);
            if !slot(tab, &rows) {
                continue;
            }
            gen.run(tab, &rows, T, &mut tplaces);
            for (j, pl) in tplaces.iter().enumerate() {
                if pl.spin == 0 {
                    continue;
                }
                let (board, lines, own) = apply(tab, &rows, T, pl);
                if lines == 0 {
                    continue;
                }
                let full = pl.spin == 2;
                let mut f = *first;
                if k == 1 {
                    f = [0; 4];
                    f[(j.min(255)) / 64] |= 1 << (j.min(255) % 64);
                }
                let kind = if full { 3 } else { 0 } + lines as usize - 1;
                pk.lines[kind] += 1;
                kind_seen[kind] = 1;
                let akey = pack(&board);
                for c in 0..2 {
                    if c == 0 && !full {
                        continue;
                    }
                    pk.pairs[if c == 0 { 0 } else { (!full) as usize }] += (c == 0 || !full) as u64;
                    or(slots[c].entry((own, lines)).or_insert([0; 4]), &f);
                    after[c].insert(akey);
                    or(&mut firsts[c], &f);
                    cum_slots[c].insert((own, lines));
                    cum_after[c].insert(akey);
                }
            }
        }
        if let Some(v) = kinds.as_deref_mut() {
            v.push(kind_seen);
        }
        for c in 0..2 {
            pk.slots[c] = slots[c].len();
            pk.slot_first[c] = slots[c].values().map(|m| ones(m) as u64).sum();
            pk.first[c] = ones(&firsts[c]);
            pk.after[c] = after[c].len();
            or(&mut cum_first[c], &firsts[c]);
            pk.cum_slots[c] = cum_slots[c].len();
            pk.cum_first[c] = ones(&cum_first[c]);
            pk.cum_after[c] = cum_after[c].len();
        }
        pk.ms = clock.elapsed().as_secs_f64() * 1000.0;
        pk.gens = gen.calls;
        out.push(pk);
        if k == max_k {
            break;
        }
        // ---- next layer
        let mut index: Map<(Key, u16), u32> = Map::default();
        let mut next: Vec<(Key, u16, Mask)> = Vec::new();
        let mut id = 0usize;
        'outer: for (key, flow, first) in &layer {
            let rows = unpack(key);
            let (o, n) = Flow::from(*flow).options(&s.next);
            for i in 0..n {
                let (p, after) = (o[i].0 as usize, o[i].1);
                if after.until_t(&s.next) as usize > max_k - k || (p == T && !tsetup) {
                    continue;
                }
                gen.run(tab, &rows, p, &mut places);
                for pl in &places {
                    let (board, lines, _) = apply(tab, &rows, p, pl);
                    if (lines > 0 && (!clears || (p == T && pl.spin != 0))) || (p == T && pl.spin != 0 && lines > 0) {
                        continue;
                    }
                    let mut f = *first;
                    if k == 1 {
                        f = [0; 4];
                        f[id.min(255) / 64] |= 1 << (id.min(255) % 64);
                        id += 1;
                    }
                    let e = (pack(&board), after.code());
                    if let Some(&at) = index.get(&e) {
                        or(&mut next[at as usize].2, &f);
                    } else {
                        if next.len() >= cap {
                            complete = false;
                            break 'outer;
                        }
                        index.insert(e, next.len() as u32);
                        next.push((e.0, e.1, f));
                    }
                }
            }
        }
        if !complete {
            break;
        }
        layer = next;
    }
    (out, complete)
}

/// Completeness only, `threads` threads inside the position. Returns per k: (milliseconds so far, T-spin pairs full, mini, nodes).
fn timed(tab: &Tab, s: &State, max_k: usize, cap: usize, clears: bool, tsetup: bool, threads: usize, prune: bool, stream: bool) -> (Vec<(f64, u64, u64, usize)>, bool) {
    let clock = Instant::now();
    let mut layer: Vec<(Key, u16)> = vec![(pack(&s.rows), s.flow.code())];
    let mut out = Vec::new();
    let mut complete = true;
    const SHARDS: usize = 64;
    for k in 1..=max_k {
        let last = k == max_k;
        // stream: the boards before the last T are tested as they are made and never stored; the T-spins found are de-duplicated instead
        let streaming = stream && k + 1 == max_k;
        let chunk = (layer.len() / (threads * 8)).max(64);
        let cursor = AtomicUsize::new(0);
        let results: Vec<(u64, u64, Vec<Vec<(Key, u16)>>, Set<(Key, u8, i8, i8)>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads).map(|_| {
                scope.spawn(|| {
                    let mut gen = Gen::default();
                    let (mut places, mut tplaces) = (Vec::new(), Vec::new());
                    let (mut full, mut mini) = (0u64, 0u64);
                    let mut buckets: Vec<Vec<(Key, u16)>> = vec![Vec::new(); SHARDS];
                    let mut found: Set<(Key, u8, i8, i8)> = Set::default();
                    let mut tp2 = Vec::new();
                    loop {
                        let start = cursor.fetch_add(chunk, Ordering::Relaxed);
                        if start >= layer.len() {
                            break;
                        }
                        for (key, flow) in &layer[start..(start + chunk).min(layer.len())] {
                            let rows = unpack(key);
                            let flow = Flow::from(*flow);
                            if flow.playable_t(&s.next) && slot(tab, &rows) {
                                gen.run(tab, &rows, T, &mut tplaces);
                                for pl in &tplaces {
                                    if pl.spin != 0 && apply(tab, &rows, T, pl).1 > 0 {
                                        if pl.spin == 2 { full += 1 } else { mini += 1 }
                                    }
                                }
                            }
                            if last {
                                continue;
                            }
                            let (o, n) = flow.options(&s.next);
                            for i in 0..n {
                                let (p, after) = (o[i].0 as usize, o[i].1);
                                let left = after.until_t(&s.next) as usize;
                                if left > max_k - k || (p == T && !tsetup) {
                                    continue;
                                }
                                gen.run(tab, &rows, p, &mut places);
                                for pl in &places {
                                    let (board, lines, _) = apply(tab, &rows, p, pl);
                                    if (lines > 0 && (!clears || (p == T && pl.spin != 0))) || (p == T && pl.spin != 0 && lines > 0) {
                                        continue;
                                    }
                                    if prune && !row_possible(&board, (max_k - k - 1) as u32) {
                                        continue;
                                    }
                                    if streaming {
                                        if after.playable_t(&s.next) && slot(tab, &board) {
                                            gen.run(tab, &board, T, &mut tp2);
                                            let key = pack(&board);
                                            for t in &tp2 {
                                                if t.spin != 0 && apply(tab, &board, T, t).1 > 0 {
                                                    found.insert((key, t.r | (t.spin << 4), t.x, t.y));
                                                }
                                            }
                                        }
                                        continue;
                                    }
                                    let e = (pack(&board), after.code());
                                    let h = (e.0[0] ^ e.0[1].rotate_left(17) ^ e.0[2].rotate_left(31) ^ e.0[3].rotate_left(47) ^ e.1 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                                    buckets[(h >> 58) as usize].push(e);
                                }
                            }
                        }
                    }
                    (full, mini, buckets, found)
                })
            }).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let full: u64 = results.iter().map(|r| r.0).sum();
        let mini: u64 = results.iter().map(|r| r.1).sum();
        if last {
            out.push((clock.elapsed().as_secs_f64() * 1000.0, full, mini, layer.len()));
            break;
        }
        if streaming {
            let mut all: Set<(Key, u8, i8, i8)> = Set::default();
            for r in &results {
                all.extend(r.3.iter().copied());
            }
            let f2 = all.iter().filter(|e| e.1 >> 4 == 2).count() as u64;
            out.push((clock.elapsed().as_secs_f64() * 1000.0, full, mini, layer.len()));
            out.push((clock.elapsed().as_secs_f64() * 1000.0, f2, all.len() as u64 - f2, 0));
            break;
        }
        // de-duplicate shard by shard
        let shard = AtomicUsize::new(0);
        let merged: Mutex<Vec<Vec<(Key, u16)>>> = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| loop {
                    let sidx = shard.fetch_add(1, Ordering::Relaxed);
                    if sidx >= SHARDS {
                        break;
                    }
                    let total: usize = results.iter().map(|r| r.2[sidx].len()).sum();
                    let mut set: Set<(Key, u16)> = Set::with_capacity_and_hasher(total, Default::default());
                    let mut v = Vec::new();
                    for r in &results {
                        for e in &r.2[sidx] {
                            if set.insert(*e) {
                                v.push(*e);
                            }
                        }
                    }
                    merged.lock().unwrap().push(v);
                });
            }
        });
        let parts = merged.into_inner().unwrap();
        let size: usize = parts.iter().map(|p| p.len()).sum();
        out.push((clock.elapsed().as_secs_f64() * 1000.0, full, mini, layer.len()));
        if size > cap {
            complete = false;
            break;
        }
        layer = parts.into_iter().flatten().collect();
    }
    (out, complete)
}


// ------------------------------------------------------------------------------------------------------------------
// Version 2: boards as ten column words, reachability on whole planes (16 lanes of u32 = x + 2), no row/column conversion.
type Cols = [u32; 10];
type Plane = [u32; 16];

#[inline(always)]
fn p_and(a: &Plane, b: &Plane) -> Plane {
    let mut o = [0u32; 16];
    for i in 0..16 {
        o[i] = a[i] & b[i];
    }
    o
}
#[inline(always)]
fn p_zero(a: &Plane) -> bool {
    let mut o = 0u32;
    for v in a {
        o |= *v;
    }
    o == 0
}
/// out[i] = a[i - k] shifted by s bits (s > 0 = up); |k| <= 2.
#[inline(always)]
fn p_move(a: &Plane, k: i32, s: i32) -> Plane {
    let mut t = [0u32; 20];
    t[2..18].copy_from_slice(a);
    let base = (2 - k) as usize;
    let src: &[u32; 16] = t[base..base + 16].try_into().unwrap();
    let mut o = [0u32; 16];
    if s >= 0 {
        let s = s as u32;
        for i in 0..16 {
            o[i] = src[i] << s;
        }
    } else {
        let s = (-s) as u32;
        for i in 0..16 {
            o[i] = src[i] >> s;
        }
    }
    o
}

struct Kicks2 {
    // [piece][from][dir] = (to, offsets with the direct test first, index of the upgrade offset or 99)
    k: Vec<Vec<Vec<(usize, Vec<(i32, i32)>, usize)>>>,
}

fn kicks2(tab: &Tab) -> Kicks2 {
    let mut k = Vec::new();
    for p in 0..7 {
        let mut a = Vec::new();
        for r in 0..4 {
            let mut b = Vec::new();
            for d in 0..3 {
                let (to, off) = &tab.kicks[p][r][d];
                let up = off.iter().position(|o| Some(*o) == tab.upgrade[r][*to]).filter(|i| *i == 4).unwrap_or(99);
                b.push((*to, off.iter().map(|o| (o.0 as i32, o.1 as i32)).collect(), up));
            }
            a.push(b);
        }
        k.push(a);
    }
    Kicks2 { k }
}

#[derive(Default)]
struct Gen2 {
    free: [Plane; 4],
    reach: [Plane; 4],
    spin: [Plane; 4],
    upg: [Plane; 4],
    ground: [Plane; 4],
    cand: [Plane; 4],
    m: [[u32; 16]; 3], // rows that miss exactly 1 / 2 / 3 adjacent cells from lane x + 2 on (set by t_slots)
    calls: u64,
}

impl Gen2 {
    /// Lines the T at (r, lane xi, bit b) clears (after t_slots).
    #[inline]
    fn t_lines(&self, tab: &Tab, r: usize, xi: usize, b: u32) -> u8 {
        let mut n = 0;
        for &(dy, min, w) in &tab.t_rows[r] {
            if w != 0 {
                n += (self.m[w - 1][xi + min] >> (b as i32 - 3 + dy) & 1) as u8;
            }
        }
        n
    }

    /// What the T at rest there can be at best without knowing how it gets there: 2 full (both front corners),
    /// 1 mini that the upgrade kick could make full, 0 mini only.
    #[inline]
    fn t_static(&self, tab: &Tab, cols: &Cols, r: usize, xi: usize, b: u32) -> u8 {
        let (px, py) = (xi as i32 - 1, b as i32 - 2);
        let occ = |cx: i32, cy: i32| -> bool { !(0..10).contains(&cx) || cy < 0 || (cy < 32 && cols[cx as usize] >> cy & 1 != 0) };
        let (a, bb, c, d) = (occ(px - 1, py + 1), occ(px + 1, py + 1), occ(px - 1, py - 1), occ(px + 1, py - 1));
        if a as u8 + bb as u8 + c as u8 + d as u8 >= 3 {
            let (f1, f2) = match r {
                0 => (a, bb),
                1 => (bb, d),
                2 => (c, d),
                _ => (a, c),
            };
            if f1 && f2 {
                return 2;
            }
            // the upgrade kick comes from rotation `from` at the origin moved back by its offset
            for from in 0..4 {
                if let Some((ox, oy)) = tab.upgrade[from][r] {
                    let (sx, sb) = (xi as i32 - ox as i32, b as i32 - oy as i32);
                    if (0..13).contains(&sx) && (0..31).contains(&sb) && self.free[from][sx as usize] >> sb & 1 != 0 {
                        return 1;
                    }
                }
            }
        }
        0
    }

    /// Fills `ground` (grounded placements below the ceiling, one rotation per cell set) and, for the T, `spin` / `upg`.
    fn run(&mut self, tab: &Tab, k2: &Kicks2, cols: &Cols, p: usize) -> bool {
        self.prepare(tab, cols, p);
        self.flood(tab, k2, cols, p)
    }

    /// Free planes of the piece.
    #[inline(never)]
    fn prepare(&mut self, tab: &Tab, cols: &Cols, p: usize) {
        self.calls += 1;
        let mut pad = [0u32; 24];
        for c in 0..10 {
            pad[c + 6] = !cols[c] & 0x0FFF_FFFF;
        }
        let nr = if p == O { 1 } else { 4 };
        for r in 0..nr {
            let cells = &tab.cells[p][r];
            let mut f = [0x7FFF_FFFFu32; 16];
            for &(dx, dy) in cells {
                let base = (4 + dx as i32) as usize;
                let s = 3 - dy as i32;
                for xi in 0..13 {
                    f[xi] &= pad[base + xi] << s;
                }
            }
            f[13] = 0;
            f[14] = 0;
            f[15] = 0;
            self.free[r] = f;
        }
    }

    /// The T at rest where it fills a row and has three corners or cannot move: planes in `cand`. False = none (no T-spin that clears).
    #[inline(never)]
    fn t_slots(&mut self, tab: &Tab, cols: &Cols) -> bool {
        self.prepare(tab, cols, T);
        // rows that miss exactly 1, 2 or 3 adjacent cells starting at column x: bit y of m[w - 1][x + 2]
        let mut pre = [0xFFFFFu32; 11];
        let mut suf = [0xFFFFFu32; 11];
        for c in 0..10 {
            pre[c + 1] = pre[c] & cols[c];
            suf[9 - c] = suf[10 - c] & cols[9 - c];
        }
        let mut m = [[0u32; 16]; 3];
        for x in 0..10usize {
            let e0 = !cols[x];
            m[0][x + 2] = pre[x] & e0 & suf[x + 1];
            if x < 9 {
                let e1 = e0 & !cols[x + 1];
                m[1][x + 2] = pre[x] & e1 & suf[x + 2];
                if x < 8 {
                    m[2][x + 2] = pre[x] & e1 & !cols[x + 2] & suf[x + 3];
                }
            }
        }
        self.m = m;
        let mut any = 0u32;
        for r in 0..4 {
            let keep = (1u32 << (CEIL + 3 - tab.maxdy[T][r])) - 1;
            let mut c = [0u32; 16];
            for &(dy, min, w) in &tab.t_rows[r] {
                if w == 0 {
                    continue;
                }
                // origin lane xi holds x = xi - 2; the run starts at column x + min = lane xi + min of m
                let src = &m[w - 1][min..min + 13];
                for xi in 0..13usize {
                    c[xi] |= src[xi] << (3 - dy);
                }
            }
            for xi in 0..13 {
                c[xi] &= self.free[r][xi] & !(self.free[r][xi] << 1) & keep;
            }
            // three corners or no way out
            for xi in 0..13usize {
                let mut g = c[xi];
                while g != 0 {
                    let b = g.trailing_zeros();
                    g &= g - 1;
                    let (px, py) = (xi as i32 - 1, b as i32 - 2);
                    let occ = |cx: i32, cy: i32| -> bool { !(0..10).contains(&cx) || cy < 0 || cols[cx as usize] >> cy & 1 != 0 };
                    let corners = occ(px - 1, py + 1) as u8 + occ(px + 1, py + 1) as u8 + occ(px - 1, py - 1) as u8 + occ(px + 1, py - 1) as u8;
                    if corners < 3 {
                        let left = xi > 0 && self.free[r][xi - 1] >> b & 1 != 0;
                        if left || self.free[r][xi + 1] >> b & 1 != 0 || self.free[r][xi] >> (b + 1) & 1 != 0 {
                            c[xi] &= !(1 << b);
                        }
                    }
                }
                any |= c[xi];
            }
            self.cand[r] = c;
        }
        any != 0
    }

    /// Reachability from the free planes: fills `reach`, `ground` and, for the T, `spin` / `upg`.
    #[inline(never)]
    fn flood(&mut self, tab: &Tab, k2: &Kicks2, cols: &Cols, p: usize) -> bool {
        let nr = if p == O { 1 } else { 4 };
        if self.free[0][5] >> 23 & 1 == 0 {
            return false;
        }
        self.reach = [[0; 16]; 4];
        if p == T {
            self.spin = [[0; 16]; 4];
            self.upg = [[0; 16]; 4];
        }
        // Every origin from the top of the stack up to the spawn row is reachable in every rotation: start from all of them.
        let mut any_col = 0u32;
        for c in cols {
            any_col |= *c;
        }
        let top = 32 - any_col.leading_zeros(); // rows 0 .. top - 1 hold cells
        let sky = if top >= 20 { 1u32 << 23 } else { ((1u32 << 24) - 1) & !((1u32 << (top + 3)) - 1) };
        let mut pend = [[0u32; 16]; 4];
        if top >= 20 {
            self.reach[0][5] = 1 << 23;
            pend[0][5] = 1 << 23;
        } else {
            for r in 0..nr {
                for i in 0..13 {
                    self.reach[r][i] = self.free[r][i] & sky;
                    pend[r][i] = self.reach[r][i];
                }
            }
        }
        let is_t = p == T;
        loop {
            let mut any = false;
            for r in 0..nr {
                if p_zero(&pend[r]) {
                    continue;
                }
                any = true;
                let mut n = pend[r];
                pend[r] = [0; 16];
                // closure under down, left and right
                loop {
                    let mut grew = 0u32;
                    for i in 0..16 {
                        let d = (n[i] >> 1) & self.free[r][i] & !self.reach[r][i];
                        self.reach[r][i] |= d;
                        n[i] |= d;
                        grew |= d;
                    }
                    for k in [-1i32, 1] {
                        let m = p_move(&n, k, 0);
                        for i in 0..16 {
                            let d = m[i] & self.free[r][i] & !self.reach[r][i];
                            self.reach[r][i] |= d;
                            n[i] |= d;
                            grew |= d;
                        }
                    }
                    if grew == 0 {
                        break;
                    }
                }
                if p == O {
                    continue;
                }
                for d in 0..3 {
                    let (to, offsets, up) = &k2.k[p][r][d];
                    let to = *to;
                    let mut cand = n;
                    for (a, &(kx, ky)) in offsets.iter().enumerate() {
                        let land = p_and(&p_move(&cand, kx, ky), &self.free[to]);
                        if p_zero(&land) {
                            continue;
                        }
                        if is_t {
                            for i in 0..16 {
                                self.spin[to][i] |= land[i];
                            }
                            if a == *up {
                                for i in 0..16 {
                                    self.upg[to][i] |= land[i];
                                }
                            }
                        }
                        let back = p_move(&land, -kx, -ky);
                        for i in 0..16 {
                            let nb = land[i] & !self.reach[to][i];
                            self.reach[to][i] |= nb;
                            pend[to][i] |= nb;
                            cand[i] &= !back[i];
                        }
                        if p_zero(&cand) {
                            break;
                        }
                    }
                }
            }
            if !any {
                break;
            }
        }
        for r in 0..nr {
            let keep = (1u32 << (CEIL + 3 - tab.maxdy[p][r])) - 1;
            for i in 0..16 {
                self.ground[r][i] = self.reach[r][i] & !(self.free[r][i] << 1) & keep;
            }
        }
        for r in 0..nr {
            let (cr, ox, oy) = tab.canon[p][r];
            if cr != r {
                let m = p_move(&self.ground[r], ox as i32, oy as i32);
                for i in 0..16 {
                    self.ground[cr][i] |= m[i];
                }
                self.ground[r] = [0; 16];
            }
        }
        true
    }

    /// 0 none, 1 mini, 2 full for the T resting at (r, lane xi, bit b).
    #[inline]
    fn spin_kind(&self, cols: &Cols, r: usize, xi: usize, b: u32) -> u8 {
        if self.spin[r][xi] >> b & 1 == 0 {
            return 0;
        }
        let (px, py) = (xi as i32 - 1, b as i32 - 2);
        let occ = |cx: i32, cy: i32| -> bool { !(0..10).contains(&cx) || cy < 0 || (cy < 32 && cols[cx as usize] >> cy & 1 != 0) };
        let (a, bb, c, d) = (occ(px - 1, py + 1), occ(px + 1, py + 1), occ(px - 1, py - 1), occ(px + 1, py - 1));
        if a as u8 + bb as u8 + c as u8 + d as u8 >= 3 {
            let (f1, f2) = match r {
                0 => (a, bb),
                1 => (bb, d),
                2 => (c, d),
                _ => (a, c),
            };
            return if (f1 && f2) || self.upg[r][xi] >> b & 1 != 0 { 2 } else { 1 };
        }
        let left = xi > 0 && self.free[r][xi - 1] >> b & 1 != 0;
        let right = self.free[r][xi + 1] >> b & 1 != 0;
        let up = self.free[r][xi] >> (b + 1) & 1 != 0;
        (!left && !right && !up) as u8
    }
}

/// The bits of v at the rows that are not in `full`, moved together.
#[cfg(target_feature = "bmi2")]
#[inline(always)]
fn squeeze(v: u32, full: u32) -> u32 {
    unsafe { core::arch::x86_64::_pext_u32(v, !full) }
}
#[cfg(not(target_feature = "bmi2"))]
#[inline(always)]
fn squeeze(v: u32, full: u32) -> u32 {
    let (mut out, mut k, mut rest, mut f) = (0u32, 0, v, full);
    for _ in 0..24 {
        if f & 1 == 0 {
            out |= (rest & 1) << k;
            k += 1;
        }
        rest >>= 1;
        f >>= 1;
    }
    out
}

/// Board after the piece at (r, x, y); lines cleared.
#[inline(always)]
fn apply2(tab: &Tab, cols: &Cols, p: usize, r: usize, x: i32, y: i32) -> (Cols, u32) {
    let mut c = *cols;
    for &(dx, dy) in &tab.cells[p][r] {
        c[(x + dx as i32) as usize] |= 1 << (y + dy as i32);
    }
    let mut full = c[0];
    for v in &c[1..] {
        full &= *v;
    }
    if full == 0 {
        return (c, 0);
    }
    for v in c.iter_mut() {
        *v = squeeze(*v, full);
    }
    (c, full.count_ones())
}

#[inline(always)]
fn legal2(cols: &Cols, cells: &[(i8, i8); 4], x: i32, y: i32) -> bool {
    cells.iter().all(|&(dx, dy)| {
        let (cx, cy) = (x + dx as i32, y + dy as i32);
        (0..10).contains(&cx) && cy >= 0 && cols[cx as usize] >> cy & 1 == 0
    })
}

/// Necessary for a clearing T-spin: a resting T that fills a row and has three corners or cannot move (as `slot`).
#[inline(always)]
fn row_ready(tab: &Tab, cols: &Cols) -> bool {
    // bit-sliced count of filled cells per row
    let (mut b0, mut b1, mut b2, mut b3) = (0u32, 0u32, 0u32, 0u32);
    for v in cols {
        let c0 = b0 & *v;
        b0 ^= *v;
        let c1 = b1 & c0;
        b1 ^= c0;
        let c2 = b2 & c1;
        b2 ^= c1;
        b3 |= c2;
    }
    let mut rows = (b3 | (b2 & b1 & b0)) & 0xFFFFF; // 7 or more
    let occ = |cx: i32, cy: i32| -> bool { !(0..10).contains(&cx) || cy < 0 || cols[cx as usize] >> cy & 1 != 0 };
    while rows != 0 {
        let y = rows.trailing_zeros() as i32;
        rows &= rows - 1;
        let mut missing = 0u32;
        for (x, v) in cols.iter().enumerate() {
            missing |= ((!*v >> y) & 1) << x;
        }
        let low = missing.trailing_zeros() as i32;
        let run = missing >> low;
        if run & (run + 1) != 0 {
            continue;
        }
        for r in 0..4 {
            let cells = &tab.cells[T][r];
            for dy in 0..3i8 {
                let (mut mask, mut min) = (0u32, 9i32);
                for c in cells.iter().filter(|c| c.1 == dy) {
                    mask |= 1 << c.0;
                    min = min.min(c.0 as i32);
                }
                if mask == 0 || (mask >> min) != run {
                    continue;
                }
                let (x, y0) = (low - min, y - dy as i32);
                if x < -1 || y0 < -1 || !legal2(cols, cells, x, y0) || legal2(cols, cells, x, y0 - 1) {
                    continue;
                }
                let (px, py) = (x + 1, y0 + 1);
                let corners = occ(px - 1, py + 1) as u8 + occ(px + 1, py + 1) as u8 + occ(px - 1, py - 1) as u8 + occ(px + 1, py - 1) as u8;
                if corners >= 3 || (!legal2(cols, cells, x - 1, y0) && !legal2(cols, cells, x + 1, y0) && !legal2(cols, cells, x, y0 + 1)) {
                    return true;
                }
            }
        }
    }
    false
}

#[inline(always)]
fn hash2(c: &Cols, flow: u16) -> u64 {
    let mut h = flow as u64 ^ 0x9E37_79B9_7F4A_7C15;
    for i in 0..5 {
        let w = c[2 * i] as u64 | (c[2 * i + 1] as u64) << 32;
        h = (h.rotate_left(27) ^ w).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    }
    h ^ (h >> 32)
}

#[derive(Default, Clone, Copy)]
struct Work {
    gens: u64,
    children: u64,
    t_tests: u64,
    t_gens: u64,
    profile: bool,
    facts: bool,   // the four facts of the way (HOLD, setup clear, T setup, tuck) are part of a board's identity
    limit_ms: f64, // give up (not complete) after this time; 0 = never
    ns_gen: u64,   // searches of setup pieces
    ns_ready: u64, // slot test
    ns_tgen: u64,  // T search and its T-spins
    parents: u64,      // boards two placements before the end whose children were tested (streamed layer)
    parents_any: u64,  // of them with a T-spin among the children
    parents_full: u64, // of them with a full T-spin among the children
}

/// Completeness only (version 2). Per k: (ms so far, full pairs, mini pairs, boards before the T). The last layer is streamed.
fn timed2(tab: &Tab, k2: &Kicks2, s: &State, max_k: usize, cap: usize, clears: bool, tsetup: bool, threads: usize, work: &mut Work) -> (Vec<(f64, u64, u64, usize)>, bool) {
    let clock = Instant::now();
    let mut root = [0u32; 10];
    for (y, row) in s.rows.iter().enumerate() {
        for (c, col) in root.iter_mut().enumerate() {
            *col |= ((*row as u32 >> c) & 1) << y;
        }
    }
    let mut layer: Vec<(Cols, u16)> = vec![(root, s.flow.code())];
    let mut out = Vec::new();
    const SHARDS: usize = 64;
    type Found = Set<(Cols, u8, i8, i8)>;
    // T-spins of one board with the T as the next placement
    fn finals(tab: &Tab, k2: &Kicks2, gen: &mut Gen2, cols: &Cols, found: &mut Found, w: &mut Work) -> u8 {
        w.t_tests += 1;
        let t0 = if w.profile { Some(Instant::now()) } else { None };
        let ready = gen.t_slots(tab, cols);
        if let Some(t) = t0 {
            w.ns_ready += t.elapsed().as_nanos() as u64;
        }
        if !ready {
            return 0;
        }
        w.t_gens += 1;
        let t0 = if w.profile { Some(Instant::now()) } else { None };
        let ok = gen.flood(tab, k2, cols, T);
        if let Some(t) = t0 {
            w.ns_tgen += t.elapsed().as_nanos() as u64;
        }
        if !ok {
            return 0;
        }
        let mut best = 0u8;
        for r in 0..4 {
            for xi in 0..13usize {
                let mut g = gen.cand[r][xi] & gen.reach[r][xi] & gen.spin[r][xi];
                while g != 0 {
                    let b = g.trailing_zeros();
                    g &= g - 1;
                    let kind = gen.spin_kind(cols, r, xi, b);
                    best = best.max(kind);
                    found.insert((*cols, r as u8 | kind << 4, xi as i8 - 2, b as i8 - 3));
                }
            }
        }
        best
    }
    for k in 1..=max_k {
        let last = k == max_k;
        let streaming = k + 1 == max_k;
        let chunk = (layer.len() / (threads * 8)).clamp(32, 512);
        let cursor = AtomicUsize::new(0);
        let results: Vec<(Found, Vec<Vec<(Cols, u16)>>, Work, Found)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads).map(|_| {
                scope.spawn(|| {
                    let mut gen = Gen2::default();
                    let mut gen_t = Gen2::default();
                    let mut found: Found = Set::default();
                    let mut found_next: Found = Set::default();
                    let mut w = Work { profile: work.profile, facts: work.facts, ..Default::default() };
                    let mut buckets: Vec<Vec<(Cols, u16)>> = vec![Vec::new(); SHARDS];
                    loop {
                        let start = cursor.fetch_add(chunk, Ordering::Relaxed);
                        if start >= layer.len() {
                            break;
                        }
                        if work.limit_ms > 0.0 && clock.elapsed().as_secs_f64() * 1000.0 > work.limit_ms {
                            cursor.store(usize::MAX / 2, Ordering::Relaxed);
                            w.t_tests = u64::MAX; // mark: cut
                            break;
                        }
                        for (cols, flow) in &layer[start..(start + chunk).min(layer.len())] {
                            // with facts: bits 12-15 of a stored board are its facts (HOLD is free again after every placement)
                            let had = if w.facts && k > 1 { *flow >> 12 } else { 0 };
                            let flow = if w.facts && k > 1 { Flow::from(*flow & 0x0FFF | 0x1000) } else { Flow::from(*flow) };
                            if flow.playable_t(&s.next) {
                                finals(tab, k2, &mut gen_t, cols, &mut found, &mut w);
                            }
                            if last {
                                continue;
                            }
                            let (o, n) = flow.options(&s.next);
                            for i in 0..n {
                                let (p, after) = (o[i].0 as usize, o[i].1);
                                if after.until_t(&s.next) as usize > max_k - k || (p == T && !tsetup) {
                                    continue;
                                }
                                w.gens += 1;
                                let t0 = if w.profile { Some(Instant::now()) } else { None };
                                let ok = gen.run(tab, k2, cols, p);
                                if let Some(t) = t0 {
                                    w.ns_gen += t.elapsed().as_nanos() as u64;
                                }
                                if !ok {
                                    continue;
                                }
                                let t_next = after.playable_t(&s.next);
                                let nr = if p == O { 1 } else { 4 };
                                let mut hit = 0u8;
                                for r in 0..nr {
                                    for xi in 0..13usize {
                                        let mut g = gen.ground[r][xi];
                                        while g != 0 {
                                            let b = g.trailing_zeros();
                                            g &= g - 1;
                                            let (board, lines) = apply2(tab, cols, p, r, xi as i32 - 2, b as i32 - 3);
                                            if lines > 0 {
                                                if !clears || (p == T && gen.spin_kind(cols, r, xi, b) != 0) {
                                                    continue;
                                                }
                                            }
                                            w.children += 1;
                                            let code = if w.facts {
                                                let held = !(flow.cur < 7 && i == 0);
                                                let straight = (!gen.free[r][xi] >> b) & ((1u32 << (24 - b)) - 1) == 0;
                                                after.code() & 0x0FFF | (had | held as u16 | ((lines > 0) as u16) << 1 | ((p == T) as u16) << 2 | (!straight as u16) << 3) << 12
                                            } else {
                                                after.code()
                                            };
                                            if streaming {
                                                if t_next {
                                                    hit = hit.max(finals(tab, k2, &mut gen_t, &board, &mut found_next, &mut w));
                                                }
                                                continue;
                                            }
                                            buckets[(hash2(&board, code) >> 58) as usize].push((board, code));
                                        }
                                    }
                                }
                                if streaming && t_next {
                                    w.parents += 1;
                                    w.parents_any += (hit > 0) as u64;
                                    w.parents_full += (hit == 2) as u64;
                                }
                            }
                        }
                    }
                    (found, buckets, w, found_next)
                })
            }).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        if results.iter().any(|r| r.2.t_tests == u64::MAX) {
            return (out, false);
        }
        let mut all: Found = Set::default();
        for r in &results {
            all.extend(r.0.iter().copied());
            work.gens += r.2.gens;
            work.children += r.2.children;
            work.t_tests += r.2.t_tests;
            work.t_gens += r.2.t_gens;
            work.ns_gen += r.2.ns_gen;
            work.ns_ready += r.2.ns_ready;
            work.ns_tgen += r.2.ns_tgen;
            work.parents += r.2.parents;
            work.parents_any += r.2.parents_any;
            work.parents_full += r.2.parents_full;
        }
        let full = all.iter().filter(|e| e.1 >> 4 == 2).count() as u64;
        if last {
            out.push((clock.elapsed().as_secs_f64() * 1000.0, full, all.len() as u64 - full, layer.len()));
            break;
        }
        if streaming {
            let mut next: Found = Set::default();
            for r in &results {
                next.extend(r.3.iter().copied());
            }
            let f2 = next.iter().filter(|e| e.1 >> 4 == 2).count() as u64;
            let (f1, m1, m2) = (full, all.len() as u64 - full, next.len() as u64 - f2);
            let ms = clock.elapsed().as_secs_f64() * 1000.0;
            out.push((ms, f1, m1, layer.len()));
            out.push((ms, f2, m2, 0));
            break;
        }
        let shard = AtomicUsize::new(0);
        let merged: Mutex<Vec<Vec<(Cols, u16)>>> = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| loop {
                    let sidx = shard.fetch_add(1, Ordering::Relaxed);
                    if sidx >= SHARDS {
                        break;
                    }
                    let total: usize = results.iter().map(|r| r.1[sidx].len()).sum();
                    let mut set: Set<(Cols, u16)> = Set::with_capacity_and_hasher(total, Default::default());
                    let mut v = Vec::with_capacity(total / 2);
                    for r in &results {
                        for e in &r.1[sidx] {
                            if set.insert(*e) {
                                v.push(*e);
                            }
                        }
                    }
                    merged.lock().unwrap().push(v);
                });
            }
        });
        let parts = merged.into_inner().unwrap();
        let size: usize = parts.iter().map(|p| p.len()).sum();
        out.push((clock.elapsed().as_secs_f64() * 1000.0, full, all.len() as u64 - full, layer.len()));
        if size > cap {
            return (out, false);
        }
        layer = parts.into_iter().flatten().collect();
    }
    (out, true)
}

// ------------------------------------------------------------------------------------------------------------------
// The result set in the player's unit: slot (T rotation, origin, lines) -> first placements with a full / with a mini T-spin.
type UKey = (u8, i8, i8, u8);
type Units = Map<UKey, (Mask, Mask)>;

#[inline(always)]
fn inside(a: &Mask, b: &Mask) -> bool {
    (0..4).all(|i| a[i] & !b[i] == 0)
}

/// All (slot, first placement) of T-spins with at most max_k placements. skip = no T search on a board whose candidate slots
/// are all known already for the first placements of the board (the result is the same set).
/// Returns (units, ms, complete, [children, slot tests, T searches, boards skipped]).
fn units(tab: &Tab, k2: &Kicks2, s: &State, max_k: usize, cap: usize, clears: bool, tsetup: bool, threads: usize, skip: bool, limit_ms: f64) -> (Units, f64, bool, [u64; 4]) {
    let clock = Instant::now();
    let mut root = [0u32; 10];
    for (y, row) in s.rows.iter().enumerate() {
        for (c, col) in root.iter_mut().enumerate() {
            *col |= ((*row as u32 >> c) & 1) << y;
        }
    }
    let mut own = [0u64; 4];
    own[3] = 1 << 63; // "the T itself is the first placement"
    let mut layer: Vec<(Cols, u16, Mask)> = vec![(root, s.flow.code(), own)];
    let mut global: Units = Units::default();
    let mut total = [0u64; 4];
    const SHARDS: usize = 64;
    fn finals(tab: &Tab, k2: &Kicks2, gen: &mut Gen2, cols: &Cols, first: &Mask, global: &Units, local: &mut Units, skip: bool, w: &mut [u64; 4]) {
        w[1] += 1;
        if !gen.t_slots(tab, cols) {
            return;
        }
        if skip {
            let mut known = true;
            'all: for r in 0..4 {
                for xi in 0..13usize {
                    let mut g = gen.cand[r][xi];
                    while g != 0 {
                        let b = g.trailing_zeros();
                        g &= g - 1;
                        let key = (r as u8, xi as i8 - 2, b as i8 - 3, gen.t_lines(tab, r, xi, b));
                        let mut have = [[0u64; 4]; 2];
                        for m in [global.get(&key), local.get(&key)].into_iter().flatten() {
                            or(&mut have[0], &m.0);
                            or(&mut have[1], &m.1);
                        }
                        let ok = inside(first, &have[0]) || (gen.t_static(tab, cols, r, xi, b) == 0 && {
                            let mut both = have[0];
                            or(&mut both, &have[1]);
                            inside(first, &both)
                        });
                        if !ok {
                            known = false;
                            break 'all;
                        }
                    }
                }
            }
            if known {
                w[3] += 1;
                return;
            }
        }
        w[2] += 1;
        if !gen.flood(tab, k2, cols, T) {
            return;
        }
        for r in 0..4 {
            for xi in 0..13usize {
                let mut g = gen.cand[r][xi] & gen.reach[r][xi] & gen.spin[r][xi];
                while g != 0 {
                    let b = g.trailing_zeros();
                    g &= g - 1;
                    let kind = gen.spin_kind(cols, r, xi, b);
                    let e = local.entry((r as u8, xi as i8 - 2, b as i8 - 3, gen.t_lines(tab, r, xi, b))).or_insert(([0; 4], [0; 4]));
                    or(if kind == 2 { &mut e.0 } else { &mut e.1 }, first);
                }
            }
        }
    }
    for k in 1..=max_k {
        let last = k == max_k;
        let streaming = k + 1 == max_k;
        let chunk = (layer.len() / (threads * 8)).clamp(32, 512);
        let cursor = AtomicUsize::new(0);
        let cut = AtomicUsize::new(0);
        let global_ref = &global;
        let results: Vec<(Units, Vec<Vec<(Cols, u16, Mask)>>, [u64; 4])> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads).map(|_| {
                scope.spawn(|| {
                    let mut gen = Gen2::default();
                    let mut gen_t = Gen2::default();
                    let mut local = Units::default();
                    let mut w = [0u64; 4];
                    let mut buckets: Vec<Vec<(Cols, u16, Mask)>> = vec![Vec::new(); SHARDS];
                    let mut id = 0usize;
                    loop {
                        let start = cursor.fetch_add(chunk, Ordering::Relaxed);
                        if start >= layer.len() {
                            break;
                        }
                        if limit_ms > 0.0 && clock.elapsed().as_secs_f64() * 1000.0 > limit_ms {
                            cut.store(1, Ordering::Relaxed);
                            cursor.store(usize::MAX / 2, Ordering::Relaxed);
                            break;
                        }
                        for (cols, flow, first) in &layer[start..(start + chunk).min(layer.len())] {
                            let flow = Flow::from(*flow);
                            if flow.playable_t(&s.next) {
                                finals(tab, k2, &mut gen_t, cols, first, global_ref, &mut local, skip, &mut w);
                            }
                            if last {
                                continue;
                            }
                            let (o, n) = flow.options(&s.next);
                            for i in 0..n {
                                let (p, after) = (o[i].0 as usize, o[i].1);
                                if after.until_t(&s.next) as usize > max_k - k || (p == T && !tsetup) {
                                    continue;
                                }
                                if !gen.run(tab, k2, cols, p) {
                                    continue;
                                }
                                let t_next = after.playable_t(&s.next);
                                let nr = if p == O { 1 } else { 4 };
                                for r in 0..nr {
                                    for xi in 0..13usize {
                                        let mut g = gen.ground[r][xi];
                                        while g != 0 {
                                            let b = g.trailing_zeros();
                                            g &= g - 1;
                                            let (board, lines) = apply2(tab, cols, p, r, xi as i32 - 2, b as i32 - 3);
                                            if lines > 0 && (!clears || (p == T && gen.spin_kind(cols, r, xi, b) != 0)) {
                                                continue;
                                            }
                                            w[0] += 1;
                                            let mut f = *first;
                                            if k == 1 {
                                                f = [0; 4];
                                                f[id.min(254) / 64] |= 1 << (id.min(254) % 64);
                                                id += 1;
                                            }
                                            if streaming {
                                                if t_next {
                                                    finals(tab, k2, &mut gen_t, &board, &f, global_ref, &mut local, skip, &mut w);
                                                }
                                                continue;
                                            }
                                            buckets[(hash2(&board, after.code()) >> 58) as usize].push((board, after.code(), f));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    (local, buckets, w)
                })
            }).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        if cut.load(Ordering::Relaxed) != 0 {
            return (global, clock.elapsed().as_secs_f64() * 1000.0, false, total);
        }
        for r in &results {
            for (key, m) in &r.0 {
                let e = global.entry(*key).or_insert(([0; 4], [0; 4]));
                or(&mut e.0, &m.0);
                or(&mut e.1, &m.1);
            }
            for i in 0..4 {
                total[i] += r.2[i];
            }
        }
        if last || streaming {
            break;
        }
        let shard = AtomicUsize::new(0);
        let merged: Mutex<Vec<Vec<(Cols, u16, Mask)>>> = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| loop {
                    let sidx = shard.fetch_add(1, Ordering::Relaxed);
                    if sidx >= SHARDS {
                        break;
                    }
                    let total: usize = results.iter().map(|r| r.1[sidx].len()).sum();
                    let mut index: Map<(Cols, u16), u32> = Map::with_capacity_and_hasher(total, Default::default());
                    let mut v: Vec<(Cols, u16, Mask)> = Vec::with_capacity(total / 2);
                    for r in &results {
                        for e in &r.1[sidx] {
                            match index.get(&(e.0, e.1)) {
                                Some(&at) => or(&mut v[at as usize].2, &e.2),
                                None => {
                                    index.insert((e.0, e.1), v.len() as u32);
                                    v.push(*e);
                                }
                            }
                        }
                    }
                    merged.lock().unwrap().push(v);
                });
            }
        });
        let parts = merged.into_inner().unwrap();
        if parts.iter().map(|p| p.len()).sum::<usize>() > cap {
            return (global, clock.elapsed().as_secs_f64() * 1000.0, false, total);
        }
        layer = parts.into_iter().flatten().collect();
    }
    // a pair known as full is not also listed as mini
    for e in global.values_mut() {
        for i in 0..4 {
            e.1[i] &= !e.0[i];
        }
    }
    (global, clock.elapsed().as_secs_f64() * 1000.0, true, total)
}

// ------------------------------------------------------------------------------------------------------------------
// Target-driven prototype ("patterns"): a T-spin needs only a few of the pieces before it (the essential ones); the others just
// have to be put somewhere. The relaxed search places at most `max_m` pieces and lets every other piece pass without touching
// the board (HOLD order kept), so its size grows with the essential pieces, not with the number of placements. What it finds
// is a pattern: slot + essential placements. Each pattern is then made real: the passed pieces get a concrete harmless place
// and the whole way is replayed with full reachability; only patterns that replay are reported.
// Not covered by design: a T as a setup piece, a parked piece that clears a line, more than max_m essential pieces.
type Steps = [u16; 8];
const NO_STEP: u16 = 0xFFFF;
#[inline]
fn step(p: usize, r: usize, x: i32, y: i32, park: bool, held: bool) -> u16 {
    p as u16 | (r as u16) << 3 | ((x + 3) as u16) << 5 | ((y + 3) as u16) << 9 | (park as u16) << 14 | (held as u16) << 15
}
#[inline]
fn unstep(v: u16) -> (usize, usize, i32, i32, bool, bool) {
    ((v & 7) as usize, (v >> 3 & 3) as usize, (v >> 5 & 15) as i32 - 3, (v >> 9 & 31) as i32 - 3, v >> 14 & 1 != 0, v >> 15 != 0)
}

#[derive(Clone)]
struct Found3 {
    slot: (u8, i8, i8, u8, u8), // rotation, x, y, lines, kind (1 mini, 2 full)
    steps: Steps,               // the way of the relaxed search: placed and passed pieces, then the T
    k: u8,
    essential: Vec<u16>,        // the placed steps without their order (piece, rotation, origin)
}

struct PatternRun {
    relaxed_ms: f64,
    real_ms: f64,
    boards: usize,
    found: usize,   // (slot, essential set) pairs of the relaxed search
    minimal: usize, // of them with no smaller essential set for the same slot
    real: Vec<(Found3, Steps)>, // patterns that replay, with the concrete way
    replays: u64,
}

fn patterns(tab: &Tab, k2: &Kicks2, s: &State, max_k: usize, max_m: usize, limit_ms: f64) -> (PatternRun, bool) {
    let clock = Instant::now();
    let mut root = [0u32; 10];
    for (y, row) in s.rows.iter().enumerate() {
        for (c, col) in root.iter_mut().enumerate() {
            *col |= ((*row as u32 >> c) & 1) << y;
        }
    }
    let mut gen = Gen2::default();
    let mut gen_t = Gen2::default();
    let mut layer: Vec<(Cols, u16, u8, Steps)> = vec![(root, s.flow.code(), 0, [NO_STEP; 8])];
    let mut found: Map<((u8, i8, i8, u8, u8), Vec<u16>), Found3> = Map::default();
    let mut boards = 0usize;
    for d in 0..max_k {
        let mut next: Vec<(Cols, u16, u8, Steps)> = Vec::new();
        let mut seen: Set<(Cols, u16, u8)> = Set::default();
        for (cols, flow, placed, steps) in &layer {
            if limit_ms > 0.0 && clock.elapsed().as_secs_f64() * 1000.0 > limit_ms {
                return (PatternRun { relaxed_ms: 0.0, real_ms: 0.0, boards, found: 0, minimal: 0, real: Vec::new(), replays: 0 }, false);
            }
            boards += 1;
            let flow = Flow::from(*flow);
            let (o, n) = flow.options(&s.next);
            for i in 0..n {
                let (p, after) = (o[i].0 as usize, o[i].1);
                let held = !(flow.cur < 7 && i == 0);
                if p == T {
                    // the T ends the way here
                    if gen_t.t_slots(tab, cols) && gen_t.flood(tab, k2, cols, T) {
                        for r in 0..4 {
                            for xi in 0..13usize {
                                let mut g = gen_t.cand[r][xi] & gen_t.reach[r][xi] & gen_t.spin[r][xi];
                                while g != 0 {
                                    let b = g.trailing_zeros();
                                    g &= g - 1;
                                    let kind = gen_t.spin_kind(cols, r, xi, b);
                                    let slot = (r as u8, xi as i8 - 2, b as i8 - 3, gen_t.t_lines(tab, r, xi, b), kind);
                                    let mut essential: Vec<u16> = steps.iter().filter(|v| **v != NO_STEP && **v >> 14 & 1 == 0).map(|v| v & 0x3FFF).collect();
                                    essential.sort();
                                    let mut way = *steps;
                                    way[d] = step(T, r, xi as i32 - 2, b as i32 - 3, false, held);
                                    found.entry((slot, essential.clone())).or_insert(Found3 { slot, steps: way, k: d as u8 + 1, essential });
                                }
                            }
                        }
                    }
                    continue;
                }
                if d + 1 >= max_k || after.until_t(&s.next) as usize > max_k - (d + 1) {
                    continue;
                }
                // the piece passes: the board stays
                let mut st = *steps;
                st[d] = step(p, 0, 0, 0, true, held);
                if seen.insert((*cols, after.code(), *placed)) {
                    next.push((*cols, after.code(), *placed, st));
                }
                // or it is one of the essential ones
                if (*placed as usize) < max_m && gen.run(tab, k2, cols, p) {
                    let nr = if p == O { 1 } else { 4 };
                    for r in 0..nr {
                        for xi in 0..13usize {
                            let mut g = gen.ground[r][xi];
                            while g != 0 {
                                let b = g.trailing_zeros();
                                g &= g - 1;
                                let (board, _) = apply2(tab, cols, p, r, xi as i32 - 2, b as i32 - 3);
                                if seen.insert((board, after.code(), *placed + 1)) {
                                    let mut st = *steps;
                                    st[d] = step(p, r, xi as i32 - 2, b as i32 - 3, false, held);
                                    next.push((board, after.code(), *placed + 1, st));
                                }
                            }
                        }
                    }
                }
            }
        }
        layer = next;
    }
    let relaxed_ms = clock.elapsed().as_secs_f64() * 1000.0;
    // a pattern is minimal when no other pattern of the same slot uses a part of its placements only
    let mut by_slot: Map<(u8, i8, i8, u8, u8), Vec<&Found3>> = Map::default();
    for f in found.values() {
        by_slot.entry(f.slot).or_default().push(f);
    }
    let mut minimal: Vec<&Found3> = Vec::new();
    for list in by_slot.values() {
        for f in list {
            let smaller = list.iter().any(|g| g.essential.len() < f.essential.len() && g.essential.iter().all(|e| f.essential.contains(e)));
            if !smaller {
                minimal.push(f);
            }
        }
    }
    minimal.sort_by_key(|f| (f.k, f.essential.len()));
    // make every minimal pattern real
    let mut real = Vec::new();
    let mut replays = 0u64;
    for f in &minimal {
        let mut way = [NO_STEP; 8];
        let mut budget = 400u32;
        if realise(tab, k2, &mut gen, f, 0, &root, &mut way, &mut budget, &mut replays) {
            real.push(((*f).clone(), way));
        }
    }
    let total = clock.elapsed().as_secs_f64() * 1000.0;
    (PatternRun { relaxed_ms, real_ms: total - relaxed_ms, boards, found: found.len(), minimal: minimal.len(), real, replays }, true)
}

fn cells_of(tab: &Tab, p: usize, r: usize, x: i32, y: i32) -> [(i32, i32); 4] {
    let c = &tab.cells[p][r];
    [(x + c[0].0 as i32, y + c[0].1 as i32), (x + c[1].0 as i32, y + c[1].1 as i32), (x + c[2].0 as i32, y + c[2].1 as i32), (x + c[3].0 as i32, y + c[3].1 as i32)]
}

/// The way of the pattern from step `at` on the real board: essential placements as they are, passed pieces at a concrete place
/// that keeps away from what is still to come. True = the T-spin is there at the end, by the full rules.
#[allow(clippy::too_many_arguments)]
fn realise(tab: &Tab, k2: &Kicks2, gen: &mut Gen2, f: &Found3, at: usize, cols: &Cols, way: &mut Steps, budget: &mut u32, replays: &mut u64) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    *replays += 1;
    let (p, r, x, y, park, held) = unstep(f.steps[at]);
    let last = at + 1 == f.k as usize;
    if last {
        if !(gen.t_slots(tab, cols) && gen.flood(tab, k2, cols, T)) {
            return false;
        }
        let (xi, b) = ((x + 2) as usize, (y + 3) as u32);
        if (gen.cand[r][xi] & gen.reach[r][xi] & gen.spin[r][xi]) >> b & 1 == 0 {
            return false;
        }
        if gen.spin_kind(cols, r, xi, b) != f.slot.4 || gen.t_lines(tab, r, xi, b) != f.slot.3 {
            return false;
        }
        way[at] = f.steps[at];
        return true;
    }
    if !gen.run(tab, k2, cols, p) {
        return false;
    }
    if !park {
        let (xi, b) = ((x + 2) as usize, (y + 3) as u32);
        if gen.ground[r][xi] >> b & 1 == 0 {
            return false;
        }
        let (board, _) = apply2(tab, cols, p, r, x, y);
        way[at] = f.steps[at];
        return realise(tab, k2, gen, f, at + 1, &board, way, budget, replays);
    }
    // cells that are still needed: of the essential placements to come and of the T
    let mut need = [0u32; 10];
    for later in at + 1..f.k as usize {
        let (lp, lr, lx, ly, lpark, _) = unstep(f.steps[later]);
        if lpark {
            continue;
        }
        for (cx, cy) in cells_of(tab, lp, lr, lx, ly) {
            if (0..10).contains(&cx) && (0..32).contains(&cy) {
                need[cx as usize] |= 1 << cy;
            }
        }
    }
    // around them one more cell is kept free too, as far as there is a choice
    let mut near = need;
    for c in 0..10 {
        near[c] |= need[c] << 1 | need[c] >> 1;
        if c > 0 {
            near[c] |= need[c - 1];
        }
        if c < 9 {
            near[c] |= need[c + 1];
        }
    }
    let mut options: Vec<(u32, usize, usize, u32)> = Vec::new();
    let nr = if p == O { 1 } else { 4 };
    for rr in 0..nr {
        for xi in 0..13usize {
            let mut g = gen.ground[rr][xi];
            while g != 0 {
                let b = g.trailing_zeros();
                g &= g - 1;
                let cells = cells_of(tab, p, rr, xi as i32 - 2, b as i32 - 3);
                if cells.iter().any(|&(cx, cy)| need[cx as usize] >> cy & 1 != 0) {
                    continue;
                }
                let mut full = 0x000F_FFFFu32;
                let mut after = *cols;
                for &(cx, cy) in &cells {
                    after[cx as usize] |= 1 << cy;
                }
                for v in &after {
                    full &= *v;
                }
                if full != 0 {
                    continue; // a passed piece does not clear a line
                }
                let close = cells.iter().filter(|&&(cx, cy)| near[cx as usize] >> cy & 1 != 0).count() as u32;
                let top = cells.iter().map(|c| c.1).max().unwrap() as u32;
                options.push((close * 100 + top, rr, xi, b));
            }
        }
    }
    options.sort();
    for &(_, rr, xi, b) in options.iter().take(8) {
        let (board, _) = apply2(tab, cols, p, rr, xi as i32 - 2, b as i32 - 3);
        way[at] = step(p, rr, xi as i32 - 2, b as i32 - 3, true, held);
        if realise(tab, k2, gen, f, at + 1, &board, way, budget, replays) {
            return true;
        }
    }
    false
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let tab = tables();
    let states = read(&args[2]);
    let num = |i: usize, d: usize| -> usize { args.get(i).map(|v| v.parse().unwrap()).unwrap_or(d) };
    let out = Mutex::new(std::fs::File::create(&args[3]).unwrap());
    match args[1].as_str() {
        "count" => {
            let (par, max_k, cap, clears, tsetup) = (num(4, 8), num(5, 4), num(6, 3_000_000), num(7, 1) != 0, num(8, 1) != 0);
            let cursor = AtomicUsize::new(0);
            std::thread::scope(|scope| {
                for _ in 0..par {
                    scope.spawn(|| loop {
                        let j = cursor.fetch_add(1, Ordering::Relaxed);
                        if j >= states.len() {
                            break;
                        }
                        let s = &states[j];
                        let (v, complete) = count(&tab, s, max_k, cap, clears, tsetup, None);
                        let a = |f: &dyn Fn(&PerK) -> String| -> String { v.iter().map(|p| f(p)).collect::<Vec<_>>().join(",") };
                        let line = format!(
                            "{{\"i\":{},\"first_t\":{},\"complete\":{},\"k_done\":{},\"nodes\":[{}],\"boards_t\":[{}],\"pairs_full\":[{}],\"pairs_mini\":[{}],\"by_kind\":[{}],\"slots_full\":[{}],\"slots_all\":[{}],\"slot_first_full\":[{}],\"slot_first_all\":[{}],\"first_full\":[{}],\"first_all\":[{}],\"after_full\":[{}],\"after_all\":[{}],\"cum_slots_full\":[{}],\"cum_slots_all\":[{}],\"cum_first_full\":[{}],\"cum_first_all\":[{}],\"cum_after_full\":[{}],\"cum_after_all\":[{}],\"ms\":[{}],\"gens\":[{}]}}\n",
                            s.index, s.flow.until_t(&s.next), complete, v.len(), a(&|p| p.nodes.to_string()), a(&|p| p.boards_t.to_string()), a(&|p| p.pairs[0].to_string()), a(&|p| p.pairs[1].to_string()),
                            a(&|p| format!("[{}]", p.lines.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))),
                            a(&|p| p.slots[0].to_string()), a(&|p| p.slots[1].to_string()), a(&|p| p.slot_first[0].to_string()), a(&|p| p.slot_first[1].to_string()),
                            a(&|p| p.first[0].to_string()), a(&|p| p.first[1].to_string()), a(&|p| p.after[0].to_string()), a(&|p| p.after[1].to_string()),
                            a(&|p| p.cum_slots[0].to_string()), a(&|p| p.cum_slots[1].to_string()), a(&|p| p.cum_first[0].to_string()), a(&|p| p.cum_first[1].to_string()),
                            a(&|p| p.cum_after[0].to_string()), a(&|p| p.cum_after[1].to_string()), a(&|p| format!("{:.2}", p.ms)), a(&|p| p.gens.to_string()));
                        out.lock().unwrap().write_all(line.as_bytes()).unwrap();
                    });
                }
            });
        }
        "time" => {
            let (threads, max_k, cap, clears, tsetup, prune, stream) = (num(4, 1), num(5, 4), num(6, 20_000_000), num(7, 1) != 0, num(8, 1) != 0, num(9, 0) != 0, num(10, 0) != 0);
            for s in &states {
                // every k is its own run: the time to be complete up to k when k is the goal
                let mut parts = Vec::new();
                let mut done = true;
                for k in 1..=max_k {
                    if !done {
                        break;
                    }
                    let (v, complete) = timed(&tab, s, k, cap, clears, tsetup, threads, prune, stream);
                    done = complete;
                    if complete {
                        let (full, mini): (u64, u64) = (v.iter().map(|x| x.1).sum(), v.iter().map(|x| x.2).sum());
                        parts.push(format!("[{:.3},{},{},{}]", v.last().unwrap().0, full, mini, v.last().unwrap().3));
                    }
                }
                let line = format!("{{\"i\":{},\"first_t\":{},\"threads\":{},\"k\":[{}]}}\n", s.index, s.flow.until_t(&s.next), threads, parts.join(","));
                out.lock().unwrap().write_all(line.as_bytes()).unwrap();
            }
        }
        "time2" => {
            // <threads> <max k> <cap> <clears> <t-setup>: version 2, every k its own run; per k [ms, full pairs, mini pairs of exactly k, boards]
            let (threads, max_k, cap, clears, tsetup) = (num(4, 1), num(5, 4), num(6, 50_000_000), num(7, 1) != 0, num(8, 1) != 0);
            let k2 = kicks2(&tab);
            for s in &states {
                let mut parts = Vec::new();
                for k in 1..=max_k {
                    let mut w = Work { profile: num(9, 0) != 0, limit_ms: num(10, 0) as f64, facts: num(11, 0) != 0, ..Default::default() };
                    let (v, complete) = timed2(&tab, &k2, s, k, cap, clears, tsetup, threads, &mut w);
                    if !complete {
                        break;
                    }
                    let e = v.last().unwrap();
                    parts.push(format!("[{:.3},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{},{},{}]", e.0, e.1, e.2, v.iter().map(|x| x.3).max().unwrap(), w.gens, w.children, w.t_tests, w.t_gens,
                        w.ns_gen as f64 / 1e6, w.ns_ready as f64 / 1e6, w.ns_tgen as f64 / 1e6, w.parents, w.parents_any, w.parents_full));
                }
                let line = format!("{{\"i\":{},\"first_t\":{},\"threads\":{},\"k\":[{}]}}\n", s.index, s.flow.until_t(&s.next), threads, parts.join(","));
                out.lock().unwrap().write_all(line.as_bytes()).unwrap();
            }
        }
        "units" => {
            // <threads> <max k> <cap> <clears> <t-setup> <skip 0|1> [limit ms]: the result set in the player's unit, every k its own run;
            // per k [ms, slots with a full T-spin, slots, (slot, first placement) full, mini, children, slot tests, T searches, boards skipped, digest]
            let (threads, max_k, cap, clears, tsetup, skip, limit) = (num(4, 1), num(5, 4), num(6, 50_000_000), num(7, 1) != 0, num(8, 1) != 0, num(9, 1) != 0, num(10, 0) as f64);
            let k2 = kicks2(&tab);
            for s in &states {
                let mut parts = Vec::new();
                for k in 1..=max_k {
                    let (u, ms, complete, w) = units(&tab, &k2, s, k, cap, clears, tsetup, threads, skip, limit);
                    if !complete {
                        break;
                    }
                    let mut digest = 0u64;
                    for (key, m) in &u {
                        let mut h = Fx::default();
                        h.write_u64(key.0 as u64 | (key.1 as u8 as u64) << 8 | (key.2 as u8 as u64) << 16 | (key.3 as u64) << 24);
                        for v in m.0.iter().chain(m.1.iter()) {
                            h.write_u64(*v);
                        }
                        digest = digest.wrapping_add(h.finish());
                    }
                    parts.push(format!("[{:.3},{},{},{},{},{},{},{},{},{}]", ms, u.values().filter(|m| ones(&m.0) > 0).count(), u.len(),
                        u.values().map(|m| ones(&m.0) as u64).sum::<u64>(), u.values().map(|m| ones(&m.1) as u64).sum::<u64>(), w[0], w[1], w[2], w[3], digest % 1_000_000_007));
                }
                let line = format!("{{\"i\":{},\"first_t\":{},\"threads\":{},\"k\":[{}]}}\n", s.index, s.flow.until_t(&s.next), threads, parts.join(","));
                out.lock().unwrap().write_all(line.as_bytes()).unwrap();
            }
        }
        "patterns" => {
            // <max k> <max essential pieces> [limit ms]: per position [ms relaxed, ms making real, boards, found, minimal, real, replays] and the
            // real patterns as [rotation, x, y, lines, kind, k, essential pieces]
            let (max_k, max_m, limit) = (num(4, 5), num(5, 3), num(6, 0) as f64);
            let k2 = kicks2(&tab);
            for s in &states {
                let (run, complete) = patterns(&tab, &k2, s, max_k, max_m, limit);
                let list: Vec<String> = run.real.iter().map(|(f, _)| format!("[{},{},{},{},{},{},{}]", f.slot.0, f.slot.1, f.slot.2, f.slot.3, f.slot.4, f.k, f.essential.len())).collect();
                let line = format!("{{\"i\":{},\"complete\":{},\"max_k\":{},\"max_m\":{},\"ms\":[{:.3},{:.3}],\"boards\":{},\"found\":{},\"minimal\":{},\"replays\":{},\"real\":[{}]}}\n",
                    s.index, complete, max_k, max_m, run.relaxed_ms, run.real_ms, run.boards, run.found, run.minimal, run.replays, list.join(","));
                out.lock().unwrap().write_all(line.as_bytes()).unwrap();
            }
        }
        "slots" => {
            // <threads> <max k> [limit ms]: the slots of the complete enumeration within max k: [rotation, x, y, lines, full units, mini units]
            let (threads, max_k, limit) = (num(4, 8), num(5, 5), num(6, 0) as f64);
            let k2 = kicks2(&tab);
            for s in &states {
                let (u, ms, complete, _) = units(&tab, &k2, s, max_k, 50_000_000, true, true, threads, true, limit);
                let list: Vec<String> = u.iter().map(|(k, m)| format!("[{},{},{},{},{},{}]", k.0, k.1, k.2, k.3, ones(&m.0), ones(&m.1))).collect();
                let line = format!("{{\"i\":{},\"complete\":{},\"max_k\":{},\"ms\":{:.3},\"slots\":[{}]}}\n", s.index, complete, max_k, ms, list.join(","));
                out.lock().unwrap().write_all(line.as_bytes()).unwrap();
            }
        }
        "bench" => {
            // boards three placements deep from the first positions
            let mut boards: Vec<[u16; 20]> = Vec::new();
            let mut gen = Gen::default();
            let mut places = Vec::new();
            for s in states.iter().take(60) {
                let mut layer = vec![s.rows];
                for _ in 0..3 {
                    let mut next = Vec::new();
                    let mut seen: Set<Key> = Set::default();
                    for (j, rows) in layer.iter().enumerate() {
                        let p = (j + next.len()) % 7;
                        gen.run(&tab, rows, p, &mut places);
                        for pl in places.iter().step_by(3) {
                            let (b, lines, _) = apply(&tab, rows, p, pl);
                            if lines == 0 && seen.insert(pack(&b)) {
                                next.push(b);
                            }
                        }
                        if next.len() > 600 {
                            break;
                        }
                    }
                    layer = next;
                }
                boards.extend(layer.into_iter().take(400));
            }
            let n = boards.len();
            let reps = 20;
            let t0 = Instant::now();
            let mut placements = 0u64;
            for _ in 0..reps {
                for (j, b) in boards.iter().enumerate() {
                    gen.run(&tab, b, j % 7, &mut places);
                    placements += places.len() as u64;
                }
            }
            let gen_ns = t0.elapsed().as_nanos() as f64 / (reps * n) as f64;
            let mut per_piece = Vec::new();
            for p in 0..7 {
                let t = Instant::now();
                for _ in 0..reps {
                    for b in &boards {
                        gen.run(&tab, b, p, &mut places);
                    }
                }
                per_piece.push(t.elapsed().as_nanos() as f64 / (reps * n) as f64);
            }
            let mut children: Vec<[u16; 20]> = Vec::new();
            for (j, b) in boards.iter().enumerate() {
                gen.run(&tab, b, j % 7, &mut places);
                for pl in &places {
                    children.push(apply(&tab, b, j % 7, pl).0);
                }
            }
            let t = Instant::now();
            let mut acc = 0u64;
            for _ in 0..reps {
                for (j, b) in boards.iter().enumerate() {
                    gen.run(&tab, b, j % 7, &mut places);
                    for pl in &places {
                        let (c, _, _) = apply(&tab, b, j % 7, pl);
                        acc = acc.wrapping_add(pack(&c)[0]);
                    }
                }
            }
            let gen_apply_ns = t.elapsed().as_nanos() as f64 / (reps * n) as f64;
            let t = Instant::now();
            let mut with_slot = 0u64;
            for _ in 0..reps {
                for c in &children {
                    with_slot += slot(&tab, c) as u64;
                }
            }
            let slot_ns = t.elapsed().as_nanos() as f64 / (reps * children.len()) as f64;
            let t = Instant::now();
            let mut set: Set<(Key, u16)> = Set::default();
            for c in &children {
                set.insert((pack(c), 0));
            }
            let insert_ns = t.elapsed().as_nanos() as f64 / children.len() as f64;
            let t = Instant::now();
            for _ in 0..reps {
                for c in &children {
                    acc = acc.wrapping_add(pack(&unpack(&pack(c)))[1]);
                }
            }
            let pack_ns = t.elapsed().as_nanos() as f64 / (reps * children.len()) as f64;
            let line = format!("{{\"boards\":{},\"children\":{},\"placements_per_search\":{:.1},\"search_ns\":{:.0},\"search_ns_by_piece_IJLOSTZ\":[{}],\"search_plus_apply_and_pack_ns\":{:.0},\"slot_test_ns_per_child\":{:.1},\"children_with_slot_share\":{:.4},\"hash_insert_ns_per_child\":{:.1},\"pack_unpack_pack_ns\":{:.1},\"x\":{}}}\n",
                n, children.len(), placements as f64 / (reps * n) as f64, gen_ns, per_piece.iter().map(|v| format!("{:.0}", v)).collect::<Vec<_>>().join(","), gen_apply_ns, slot_ns,
                with_slot as f64 / (reps * children.len()) as f64, insert_ns, pack_ns, acc % 7);
            out.lock().unwrap().write_all(line.as_bytes()).unwrap();
            print!("{}", line);
        }
        "res" => {
            let max_k = num(4, 4);
            for s in &states {
                let mut kinds = Vec::new();
                count(&tab, s, max_k, usize::MAX, true, true, Some(&mut kinds));
                let line = format!("{{\"i\":{},\"res\":[{}]}}\n", s.index, kinds.iter().map(|k| format!("[{}]", k.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))).collect::<Vec<_>>().join(","));
                out.lock().unwrap().write_all(line.as_bytes()).unwrap();
            }
        }
        _ => panic!("unknown command"),
    }
}
