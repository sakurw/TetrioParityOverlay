//! Failure proofs for a KNOWN piece sequence: first the measurement "how many sequences are feasible at all".
//! movegen.rs, tables.rs and net.rs are unchanged copies from benchmarks/exact_fullboard2 (rules: no ordinary line clear,
//! T only as a T-spin that clears a row, nothing above row 20, hold with the one-hold-per-piece lock).
mod movegen;
mod net;
mod tables;
use movegen::*;
use std::collections::HashSet;
use std::io::Write;

const T: u8 = 5;
const NONE: u8 = 7;
const LOCKED: u8 = 8;

extern "system" {
    fn GetCurrentProcess() -> isize;
    fn SetProcessAffinityMask(h: isize, mask: usize) -> i32;
    fn SetPriorityClass(h: isize, class: u32) -> i32;
}
/// Logical CPUs 16-31 only, below normal priority (the machine runs timed tests on the other CPUs).
fn polite() {
    unsafe {
        SetProcessAffinityMask(GetCurrentProcess(), 0xFFFF_0000);
        SetPriorityClass(GetCurrentProcess(), 0x4000);
    }
}

#[derive(Clone, Copy)]
struct St { b: Board, hold: u8, w: [u8; 6], bag: u8 }
fn load(path: &str) -> Vec<St> {
    std::fs::read(path).unwrap().chunks_exact(48).map(|c| {
        let r: Vec<u16> = c[..40].chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect();
        St { b: from_rows(&r), hold: c[40], w: c[41..47].try_into().unwrap(), bag: c[47] }
    }).collect()
}
struct Rng(u64);
impl Rng {
    fn next(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (((z ^ (z >> 31)) >> 32) * n as u64 >> 32) as u32
    }
}
/// The visible queue followed by random 7-bag draws: (pieces, bag set left after each piece).
fn sequence(s: &St, seed: u64, len: usize) -> (Vec<u8>, Vec<u8>) {
    let mut rng = Rng(seed);
    let mut seq = s.w.to_vec();
    let mut bag = s.bag;
    let mut after = vec![0u8; 6];
    after[5] = bag;
    while seq.len() < len {
        let k = rng.next(bag.count_ones());
        let p = (0..7u8).filter(|p| bag >> p & 1 != 0).nth(k as usize).unwrap();
        bag &= !(1 << p);
        if bag == 0 { bag = 127 }
        seq.push(p);
        after.push(bag);
    }
    (seq, after)
}

/// Children of (board, hold) for the current piece c: (board, hold, T-spin made).
fn children(b: &Board, hold: u8, c: u8, out: &mut Vec<(Board, u8, bool)>, tmp: &mut Vec<Board>) {
    out.clear();
    let unlocked = if hold >= LOCKED { hold - LOCKED } else { hold };
    tmp.clear();
    expand(b, c as usize, tmp);
    for k in tmp.iter() { out.push((*k, unlocked, c == T)) }
    if hold == NONE {
        out.push((*b, c + LOCKED, false));
    } else if hold < NONE && hold != c {
        tmp.clear();
        expand(b, hold as usize, tmp);
        for k in tmp.iter() { out.push((*k, c, hold == T)) }
    }
}

thread_local! { static LINES: std::cell::Cell<u16> = const { std::cell::Cell::new(0) }; }
/// Clairvoyant beam search on one sequence: most T-spins reached, and the ply at which `aim` was reached (0 = not).
fn beam(net: &net::Net, s: &St, seq: &[u8], after: &[u8], aim: u32, width: usize, mode: u32) -> (u32, usize) {
    // lines: rows cleared by each T-spin so far, 2 bits each (first spin in the lowest bits)
    #[derive(Clone, Copy)]
    struct Node { b: Board, hold: u8, left: u32, score: f32, lines: u16 }
    let cells = |b: &Board| b.iter().map(|c| c.count_ones()).sum::<u32>();
    let mut cur = vec![Node { b: s.b, hold: s.hold, left: aim, score: 0., lines: 0 }];
    let (mut kids, mut tmp) = (Vec::new(), Vec::new());
    let mut best = 0;
    for ply in 0..seq.len() - 6 {
        let c = seq[ply];
        let rest = &seq[ply + 1..ply + 6];
        let ctx_bag = after[ply + 5];
        let mut next: Vec<Node> = Vec::new();
        let mut seen: HashSet<(Board, u8, u32)> = HashSet::new();
        for nd in &cur {
            children(&nd.b, nd.hold, c, &mut kids, &mut tmp);
            for &(b, h, spin) in &kids {
                let left = nd.left - spin as u32;
                let mut lines = nd.lines;
                if spin { lines |= (((cells(&nd.b) + 4 - cells(&b)) / 10) as u16) << (2 * (aim - nd.left)) }
                if aim - left > best { best = aim - left; LINES.with(|l| l.set(lines)) }
                if left == 0 { LINES.with(|l| l.set(lines)); return (aim, ply + 1) }
                if seen.insert((b, h, left)) { next.push(Node { b, hold: h, left, score: 0., lines }) }
            }
        }
        if next.is_empty() { break }
        for nd in next.iter_mut() {
            let l = net.logits(&nd.b, nd.hold & 7, rest, ctx_bag);
            // estimated chance of the spins still needed (mode 0); spins done first, then the chance of the next one
            // (mode 1); chance of the next two + 4 per spin done (mode 2)
            let done = (aim - nd.left) as f32;
            nd.score = match mode {
                1 => 100. * done + l[0],
                2 => 4. * done + l[0] + l[(nd.left as usize).min(2) - 1],
                3 => 2. * done + l[nd.left as usize - 1],
                _ => l[nd.left as usize - 1],
            };
        }
        if next.len() > width {
            next.select_nth_unstable_by(width, |x, y| y.score.total_cmp(&x.score));
            next.truncate(width);
        }
        cur = next;
    }
    (best, 0)
}

/// feasible <states48> <net> <out.tsv> <sequences per state> <aim> <width> <threads>
/// Line: state sequence aim width best_spins ply_of_success seconds
fn cmd_feasible(a: &[String]) {
    use std::sync::{atomic::{AtomicUsize, Ordering}, Mutex};
    let st = load(&a[0]);
    let net = net::Net::load(&a[1]);
    let (k, aim, width, threads): (usize, u32, usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap(), a[5].parse().unwrap(), a[6].parse().unwrap());
    let done: HashSet<(usize, usize, u32, usize)> = std::fs::read_to_string(&a[2]).unwrap_or_default().lines().map(|l| { let f: Vec<&str> = l.split('\t').collect(); (f[0].parse().unwrap(), f[1].parse().unwrap(), f[2].parse().unwrap(), f[3].parse().unwrap()) }).collect();
    let out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&a[2]).unwrap());
    let only: Option<HashSet<(usize, usize)>> = std::env::var("ONLY").ok().map(|p| std::fs::read_to_string(p).unwrap().lines().map(|l| { let f: Vec<&str> = l.split_whitespace().collect(); (f[0].parse().unwrap(), f[1].parse().unwrap()) }).collect());
    let mode: u32 = std::env::var("MODE").ok().map_or(0, |x| x.parse().unwrap());
    let jobs: Vec<(usize, usize)> = (0..k).flat_map(|q| (0..st.len()).map(move |i| (i, q))).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let j = next.fetch_add(1, Ordering::Relaxed);
                if j >= jobs.len() || std::path::Path::new("STOP").exists() { return }
                let (i, q) = jobs[j];
                if done.contains(&(i, q, aim, width)) || only.as_ref().is_some_and(|o| !o.contains(&(i, q))) { continue }
                let (seq, after) = sequence(&st[i], 0xFA11 ^ (i as u64) << 20 ^ q as u64, 70);
                let t = std::time::Instant::now();
                let (best, ply) = beam(&net, &st[i], &seq, &after, aim, width, mode);
                let ln = LINES.with(|l| l.get());
                let per: Vec<String> = (0..best).map(|k| (ln >> (2 * k) & 3).to_string()).collect();
                writeln!(out.lock().unwrap(), "{i}\t{q}\t{aim}\t{width}\t{best}\t{ply}\t{:.2}\t{}", t.elapsed().as_secs_f64(), per.join("")).unwrap();
            });
        }
    });
}

/// Exhaustive depth-first search on one sequence with a table of failed (board, hold, ply, spins left).
/// 1 = feasible (found), 0 = proven infeasible, 2 = node budget used up.
struct Dfs<'a> { net: &'a net::Net, seq: &'a [u8], after: &'a [u8], fail: HashSet<(Board, u8, u16)>, nodes: u64, limit: u64 }
impl<'a> Dfs<'a> {
    fn go(&mut self, b: &Board, hold: u8, ply: usize, left: u32) -> u8 {
        if left == 0 { return 1 }
        if ply + 6 >= self.seq.len() { return 2 }
        let key = (*b, hold, (ply as u16) << 3 | left as u16);
        if self.fail.contains(&key) { return 0 }
        self.nodes += 1;
        if self.nodes > self.limit { return 2 }
        let (mut kids, mut tmp) = (Vec::new(), Vec::new());
        children(b, hold, self.seq[ply], &mut kids, &mut tmp);
        let rest = &self.seq[ply + 1..ply + 6];
        let mut sc: Vec<(f32, Board, u8, u32)> = kids.iter().map(|&(nb, h, spin)| {
            let l = left - spin as u32;
            (if l == 0 { f32::MAX } else { self.net.logits(&nb, h & 7, rest, self.after[ply + 5])[l as usize - 1] + 3. * spin as u32 as f32 }, nb, h, l)
        }).collect();
        sc.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut open = false;
        for (_, nb, h, l) in sc {
            match self.go(&nb, h, ply + 1, l) { 1 => return 1, 2 => { open = true; if self.nodes > self.limit { return 2 } } _ => {} }
        }
        if open { return 2 }
        self.fail.insert(key);
        0
    }
}

/// exhaust <states48> <net> <out.tsv> <jobs file: "state sequence" per line> <aim> <node limit> <threads>
/// Line: state sequence aim result (1 found, 0 infeasible, 2 open) nodes seconds
fn cmd_exhaust(a: &[String]) {
    use std::sync::{atomic::{AtomicUsize, Ordering}, Mutex};
    let st = load(&a[0]);
    let net = net::Net::load(&a[1]);
    let jobs: Vec<(usize, usize)> = std::fs::read_to_string(&a[3]).unwrap().lines().map(|l| { let f: Vec<&str> = l.split_whitespace().collect(); (f[0].parse().unwrap(), f[1].parse().unwrap()) }).collect();
    let (aim, limit, threads): (u32, u64, usize) = (a[4].parse().unwrap(), a[5].parse().unwrap(), a[6].parse().unwrap());
    let out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&a[2]).unwrap());
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let j = next.fetch_add(1, Ordering::Relaxed);
                if j >= jobs.len() || std::path::Path::new("STOP").exists() { return }
                let (i, q) = jobs[j];
                let (seq, after) = sequence(&st[i], 0xFA11 ^ (i as u64) << 20 ^ q as u64, 70);
                let t = std::time::Instant::now();
                let mut d = Dfs { net: &net, seq: &seq, after: &after, fail: HashSet::new(), nodes: 0, limit };
                let r = d.go(&st[i].b, st[i].hold, 0, aim);
                writeln!(out.lock().unwrap(), "{i}\t{q}\t{aim}\t{r}\t{}\t{:.2}", d.nodes, t.elapsed().as_secs_f64()).unwrap();
            });
        }
    });
}

// ------------------------------------------------ row-count relaxation ------------------------------------------------
/// The board is reduced to the number of empty cells per row (20 rows). A piece is reduced to its cells per row
/// (bottom to top) for each orientation and may be put at any height where every touched row has room: a non-T piece
/// must leave at least one empty cell in each row (no ordinary line clear), a T must complete at least one row;
/// completed rows vanish and empty rows come in at the top. Columns, support, reachability and the T-spin test are
/// dropped. Every real move is a move here (same piece, same rows, same number of cells per row, same completed rows),
/// so if n T-spins are impossible here they are impossible in the game.
const PROF: [&[&[u8]]; 7] = [
    &[&[4], &[1, 1, 1, 1]],                         // I
    &[&[3, 1], &[1, 3], &[2, 1, 1], &[1, 1, 2]],    // J
    &[&[3, 1], &[1, 3], &[2, 1, 1], &[1, 1, 2]],    // L
    &[&[2, 2]],                                     // O
    &[&[2, 2], &[1, 2, 1]],                         // S
    &[&[3, 1], &[1, 3], &[1, 2, 1]],                // T
    &[&[2, 2], &[1, 2, 1]],                         // Z
];
type Rows = [u8; 20];
fn to_counts(b: &Board) -> Rows {
    let r = to_rows(b);
    std::array::from_fn(|y| 10 - r[y].count_ones() as u8)
}
fn abs_children(d: &Rows, p: u8, out: &mut Vec<(Rows, u32)>) {
    for prof in PROF[p as usize] {
        for y0 in 0..=20 - prof.len() {
            let mut e = *d;
            let mut ok = true;
            let mut full = 0u32;
            for (i, &c) in prof.iter().enumerate() {
                let v = e[y0 + i];
                if p == T { if c > v { ok = false; break } } else if c + 1 > v { ok = false; break }
                e[y0 + i] = v - c;
                if v == c { full |= 1 << (y0 + i) }
            }
            if !ok || (p == T && full == 0) { continue }
            if full != 0 {
                let mut k = 0;
                let mut f = [10u8; 20];
                for y in 0..20 { if full >> y & 1 == 0 { f[k] = e[y]; k += 1 } }
                e = f;
            }
            out.push((e, full.count_ones()));
        }
    }
}
struct Abs<'a> { seq: &'a [u8], fail: HashSet<(Rows, u8, u16)>, nodes: u64, limit: u64 }
impl<'a> Abs<'a> {
    fn go(&mut self, d: &Rows, hold: u8, ply: usize, left: u32) -> u8 {
        if left == 0 { return 1 }
        if ply + 6 >= self.seq.len() { return 2 }
        let key = (*d, hold, (ply as u16) << 3 | left as u16);
        if self.fail.contains(&key) { return 0 }
        self.nodes += 1;
        if self.nodes > self.limit { return 2 }
        let c = self.seq[ply];
        let unlocked = if hold >= LOCKED { hold - LOCKED } else { hold };
        let mut kids: Vec<(i32, Rows, u8, u32)> = Vec::new();
        let mut tmp = Vec::new();
        abs_children(d, c, &mut tmp);
        for &(e, lines) in &tmp { kids.push((if c == T { 1000 + lines as i32 } else { -(e.iter().rposition(|v| *v < 10).map_or(0, |y| y as i32)) }, e, unlocked, left - (c == T) as u32)) }
        if hold == NONE {
            kids.push((-50, *d, c + LOCKED, left));
        } else if hold < NONE && hold != c {
            tmp.clear();
            abs_children(d, hold, &mut tmp);
            for &(e, lines) in &tmp { kids.push((if hold == T { 1000 + lines as i32 } else { -(e.iter().rposition(|v| *v < 10).map_or(0, |y| y as i32)) }, e, c, left - (hold == T) as u32)) }
        }
        kids.sort_unstable_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        kids.dedup_by(|x, y| x.1 == y.1 && x.2 == y.2 && x.3 == y.3);
        let mut open = false;
        for (_, e, h, l) in kids {
            match self.go(&e, h, ply + 1, l) { 1 => return 1, 2 => { open = true; if self.nodes > self.limit { return 2 } } _ => {} }
        }
        if open { return 2 }
        self.fail.insert(key);
        0
    }
}

// ------------------------------------------------ projection relaxation ------------------------------------------------
/// Tighter relaxation: the board is reduced to its projections: empty cells per row, height of each column (highest
/// filled cell + 1) and number of empty cells below that height per column. A piece keeps its real shape and column.
/// It may end at the height where a straight drop on the column heights stops, or lower; cells below a column's height
/// use up that column's empty cells. Row rules as in the row-count relaxation. After a T clears rows, a column's height
/// drops by the number of cleared rows below its top (an upper bound of the real height; the difference is counted as
/// empty cells of the column, which it is). Every real move is a move here, with projections that bound the real ones
/// from the permissive side, so "impossible here" implies "impossible in the game".
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Pj { d: Rows, h: [u8; 10], holes: [u8; 10] }
fn project(b: &Board) -> Pj {
    let mut p = Pj { d: to_counts(b), h: [0; 10], holes: [0; 10] };
    for x in 0..10 {
        p.h[x] = 32 - b[x].leading_zeros() as u8;
        p.holes[x] = p.h[x] - b[x].count_ones() as u8;
    }
    p
}
fn pj_children(s: &Pj, p: u8, out: &mut Vec<(Pj, u32)>) {
    let orient = if p == 3 { 1 } else if p == 0 || p == 4 || p == 6 { 2 } else { 4 };
    for r in 0..orient {
        let cells = tables::CELLS[p as usize][r];
        let (minx, maxx) = (cells.iter().map(|c| c.0).min().unwrap(), cells.iter().map(|c| c.0).max().unwrap());
        let miny = cells.iter().map(|c| c.1).min().unwrap();
        for x0 in -minx..(10 - maxx) {
            // straight drop: lowest offset y such that every cell is above its column height
            let mut top = 0i32;
            for &(dx, dy) in &cells { top = top.max(s.h[(x0 + dx) as usize] as i32 - dy) }
            let mut y0 = top;
            while y0 + miny >= 0 {
                let mut e = *s;
                let mut ok = true;
                let mut below = [0u8; 10];
                for &(dx, dy) in &cells {
                    let (x, y) = ((x0 + dx) as usize, (y0 + dy) as usize);
                    if y >= 20 || e.d[y] == 0 { ok = false; break }
                    e.d[y] -= 1;
                    if (y as u8) < s.h[x] { below[x] += 1 }
                }
                if ok {
                    let mut full = 0u32;
                    for &(_, dy) in &cells {
                        let y = (y0 + dy) as usize;
                        if e.d[y] == 0 { full |= 1 << y }
                    }
                    if (p != T && full != 0) || (p == T && full == 0) { ok = false }
                    if ok {
                        for x in 0..10 { if below[x] > e.holes[x] { ok = false } }
                    }
                    if ok {
                        for x in 0..10 {
                            let ys: Vec<i32> = cells.iter().filter(|c| (x0 + c.0) as usize == x).map(|c| y0 + c.1).collect();
                            if ys.is_empty() { continue }
                            e.holes[x] -= below[x];
                            let nt = (*ys.iter().max().unwrap() + 1) as u8;
                            if nt > s.h[x] {
                                let above = ys.iter().filter(|y| **y as u8 >= s.h[x]).count() as u8;
                                e.holes[x] += nt - s.h[x] - above;
                                e.h[x] = nt;
                            }
                        }
                        if full != 0 {
                            let mut k = 0;
                            let mut f = [10u8; 20];
                            for y in 0..20 { if full >> y & 1 == 0 { f[k] = e.d[y]; k += 1 } }
                            e.d = f;
                            for x in 0..10 {
                                let cut = (full & ((1u32 << e.h[x]) - 1)).count_ones() as u8;
                                e.h[x] -= cut;
                            }
                        }
                        out.push((e, full.count_ones()));
                    }
                }
                y0 -= 1;
            }
        }
    }
}
struct Proj<'a> { seq: &'a [u8], fail: HashSet<(Pj, u8, u16)>, nodes: u64, limit: u64 }
impl<'a> Proj<'a> {
    fn go(&mut self, d: &Pj, hold: u8, ply: usize, left: u32) -> u8 {
        if left == 0 { return 1 }
        if ply + 6 >= self.seq.len() { return 2 }
        let key = (*d, hold, (ply as u16) << 3 | left as u16);
        if self.fail.contains(&key) { return 0 }
        self.nodes += 1;
        if self.nodes > self.limit { return 2 }
        let c = self.seq[ply];
        let unlocked = if hold >= LOCKED { hold - LOCKED } else { hold };
        let score = |e: &Pj, lines: u32, t: bool| if t { 10_000 + lines as i32 } else { -(e.h.iter().map(|v| *v as i32).sum::<i32>() + 3 * e.holes.iter().map(|v| *v as i32).sum::<i32>()) };
        let mut kids: Vec<(i32, Pj, u8, u32)> = Vec::new();
        let mut tmp = Vec::new();
        pj_children(d, c, &mut tmp);
        for &(e, lines) in &tmp { kids.push((score(&e, lines, c == T), e, unlocked, left - (c == T) as u32)) }
        if hold == NONE {
            kids.push((score(d, 0, false) - 2, *d, c + LOCKED, left));
        } else if hold < NONE && hold != c {
            tmp.clear();
            pj_children(d, hold, &mut tmp);
            for &(e, lines) in &tmp { kids.push((score(&e, lines, hold == T), e, c, left - (hold == T) as u32)) }
        }
        kids.sort_unstable_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        kids.dedup_by(|x, y| x.1 == y.1 && x.2 == y.2 && x.3 == y.3);
        let mut open = false;
        for (_, e, h, l) in kids {
            match self.go(&e, h, ply + 1, l) { 1 => return 1, 2 => { open = true; if self.nodes > self.limit { return 2 } } _ => {} }
        }
        if open { return 2 }
        self.fail.insert(key);
        0
    }
}

/// abstract <states48> <out.tsv> <sequences per state> <aim> <node limit> <threads>
/// Line: state sequence aim result (1 feasible in the relaxation, 0 infeasible = infeasible in the game, 2 open) nodes seconds
fn cmd_abstract(a: &[String]) {
    use std::sync::{atomic::{AtomicUsize, Ordering}, Mutex};
    let st = load(&a[0]);
    let (k, aim, limit, threads): (usize, u32, u64, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap(), a[4].parse().unwrap(), a[5].parse().unwrap());
    let out = Mutex::new(std::fs::File::create(&a[1]).unwrap());
    let jobs: Vec<(usize, usize)> = (0..k).flat_map(|q| (0..st.len()).map(move |i| (i, q))).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let j = next.fetch_add(1, Ordering::Relaxed);
                if j >= jobs.len() { return }
                let (i, q) = jobs[j];
                let (seq, _) = sequence(&st[i], 0xFA11 ^ (i as u64) << 20 ^ q as u64, 70);
                let t = std::time::Instant::now();
                let (r, nodes) = if std::env::var("PROJ").is_ok() {
                    let mut d = Proj { seq: &seq, fail: HashSet::new(), nodes: 0, limit };
                    (d.go(&project(&st[i].b), st[i].hold, 0, aim), d.nodes)
                } else {
                    let mut d = Abs { seq: &seq, fail: HashSet::new(), nodes: 0, limit };
                    (d.go(&to_counts(&st[i].b), st[i].hold, 0, aim), d.nodes)
                };
                writeln!(out.lock().unwrap(), "{i}\t{q}\t{aim}\t{r}\t{nodes}\t{:.2}", t.elapsed().as_secs_f64()).unwrap();
            });
        }
    });
}

fn main() {
    polite();
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some("feasible") => cmd_feasible(&a[2..]),
        Some("exhaust") => cmd_exhaust(&a[2..]),
        Some("abstract") => cmd_abstract(&a[2..]),
        _ => eprintln!("commands: feasible"),
    }
}
