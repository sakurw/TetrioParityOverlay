#[allow(dead_code)]
#[path = "../../exact_fullboard/src/movegen.rs"]
mod movegen;
#[path = "../../exact_fullboard/src/tables.rs"]
mod tables;
mod crop;
#[allow(dead_code)]
#[path = "../../exact_fullboard/src/net.rs"]
mod net;
#[allow(dead_code)]
mod solver_crop;
use solver_crop as sv;
use std::collections::{HashMap, HashSet};
use movegen::*;
use std::io::Write;

fn states(path: &str) -> Vec<(Board, [u8; 8])> {
    std::fs::read(path).unwrap().chunks_exact(48).map(|c| {
        let r: Vec<u16> = c[..40].chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect();
        (from_rows(&r), c[40..48].try_into().unwrap())
    }).collect()
}

/// rows <states.bin> <out.tsv> [limit]: index, lowest row for n = 1..5, sets looked at
fn cmd_rows(a: &[String]) {
    let limit = a.get(2).map_or(200_000, |v| v.parse().unwrap());
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[1]).unwrap());
    for (i, (b, _)) in states(&a[0]).iter().enumerate() {
        let l = crop::lowest(b, 5, limit);
        writeln!(f, "{i}\t{}\t{}\t{}\t{}\t{}\t{}", l.row[0], l.row[1], l.row[2], l.row[3], l.row[4], l.sets).unwrap();
    }
}

/// solve <states.bin> <out.tsv> <n> <node limit> <seconds> <mode: full | crop | count> <order net> [MB]
/// Line: index lo hi nodes det seconds aborted distinct keys (full, cropped; mode count only)
fn cmd_solve(a: &[String]) {
    let (n, nodes, secs): (u32, u64, f64) = (a[2].parse().unwrap(), a[3].parse().unwrap(), a[4].parse().unwrap());
    let (feas, net) = (sv::Feas::new(), net::Net::load(&a[6]));
    let mut s = sv::Solver::new(a.get(7).map_or(512, |v| v.parse().unwrap()), &feas, Some(&net));
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[1]).unwrap());
    for (i, (b, r)) in states(&a[0]).iter().enumerate() {
        s.tt.clear();
        s.crop = sv::Crop::new(a[5] == "crop", a[5] == "count");
        let before = s.st.nodes + s.st.det;
        let (nd, dt) = (s.st.nodes, s.st.det);
        s.limit = before + nodes;
        let t = std::time::Instant::now();
        s.deadline = Some(t + std::time::Duration::from_secs_f64(secs));
        let st = sv::State { b: *b, hold: r[0], w: r[1..7].try_into().unwrap(), bag: r[7] };
        let (lo, hi) = s.solve(&st, n);
        writeln!(f, "{i}\t{lo:.7}\t{hi:.7}\t{}\t{}\t{:.3}\t{}\t{}\t{}", s.st.nodes - nd, s.st.det - dt, t.elapsed().as_secs_f64(), s.aborted as u8, s.crop.full.len(), s.crop.cut.len()).unwrap();
        f.flush().unwrap();
    }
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

/// query <states.bin> <table.ptb> <out.tsv> <beam>: plays the visible rest of the bag (a beam per number of T-spins, simple order) and
/// looks the end positions up by board and hold, for n = 1..5. Line: index n ends hit_full hit_crop hit_crop_higher_ceiling
/// (an entry exists; for the last one with a ceiling that is not higher than the one of the position: a lower bound stays valid then)
fn cmd_query(a: &[String]) {
    let raw = std::fs::read(&a[1]).unwrap();
    assert!(&raw[..4] == b"PTB1");
    let count = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
    let mut memo: HashMap<Board, [i32; 5]> = HashMap::new();
    let mut low = |b: &Board| *memo.entry(*b).or_insert_with(|| crop::lowest(b, 5, 20_000).row);
    let (mut full, mut cut, mut content) = (HashSet::new(), HashSet::new(), HashMap::<(Board, u8, u8), i32>::new());
    let (mut at, mut tall) = (8, 0);
    for _ in 0..count {
        let r: Vec<u16> = raw[at..at + 40].chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect();
        let (b, h, n) = (from_rows(&r), raw[at + 40], raw[at + 41]);
        let c = crop::crop_rows(low(&b)[n as usize - 1]);
        full.insert((b, h, n));
        let d = b.map(|x| x >> c);
        cut.insert((d, c, h, n));
        let e = content.entry((d, h, n)).or_insert(-1);
        *e = (*e).max(c);
        tall += (b.iter().map(|x| 32 - x.leading_zeros()).min().unwrap() >= 6) as usize;
        at += 45 + if raw[at + 44] == 1 { 630 } else { 0 };
    }
    println!("table: {count} entries, {tall} with lowest column >= 6; distinct cropped {}", cut.len());
    let beam: usize = a[3].parse().unwrap();
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[2]).unwrap());
    let mut kids = Vec::new();
    for (i, (b0, r)) in states(&a[0]).iter().enumerate() {
        let g = r[7];
        let left = if g == 127 { 6 } else { g.count_ones() as usize - 1 };
        let mut now = vec![(*b0, r[0], 0u8)];
        for j in 0..left {
            let c = r[1 + j];
            let mut next: HashSet<(Board, u8, u8)> = HashSet::new();
            for (b, h, t) in &now {
                let hold = if *h >= 8 { h - 8 } else { *h };
                kids.clear();
                expand(b, c as usize, &mut kids);
                for k in &kids { next.insert((*k, hold, t + (c == 5) as u8)); }
                if *h == 7 { next.insert((*b, c + 8, *t)); } else if *h < 7 && *h != c {
                    kids.clear();
                    expand(b, *h as usize, &mut kids);
                    for k in &kids { next.insert((*k, c, t + (*h == 5) as u8)); }
                }
            }
            now.clear();
            for t in 0..=6u8 {
                let mut v: Vec<_> = next.iter().filter(|s| s.2 == t).copied().collect();
                v.sort_by_key(|s| (-heur(&s.0), *s));
                v.truncate(beam);
                now.extend(v);
            }
        }
        for n in 1..=5u8 {
            let (mut x, mut y, mut z) = (0, 0, 0);
            for (b, h, t) in &now {
                if *t >= n { continue }
                let m = n - t;
                if full.contains(&(*b, *h, m)) { x += 1 }
                let c = crop::crop_rows(low(b)[m as usize - 1]);
                let d = b.map(|x| x >> c);
                if cut.contains(&(d, c, *h, m)) { y += 1 }
                if content.get(&(d, *h, m)).is_some_and(|e| *e >= c) { z += 1 }
            }
            writeln!(f, "{i}\t{n}\t{}\t{x}\t{y}\t{z}", now.len()).unwrap();
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(|s| s.as_str()) {
        Some("rows") => cmd_rows(&a[1..]),
        Some("solve") => cmd_solve(&a[1..]),
        Some("query") => cmd_query(&a[1..]),
        _ => eprintln!("commands: rows, solve, query"),
    }
}
