mod bag;
mod free;
mod movegen;
mod relax;
mod net;
mod solver;
mod tables;
mod wild;
use movegen::*;
use std::io::{Read, Write};

fn read(path: &str) -> Vec<u8> {
    let mut v = Vec::new();
    std::fs::File::open(path).unwrap().read_to_end(&mut v).unwrap();
    v
}

/// expand <boards.u16x20> <out.bin>: all 7 pieces per board; out = [u32 board, u32 piece, 20 x u16 rows] per child
fn cmd_expand(a: &[String]) {
    let raw = read(&a[0]);
    let boards: Vec<Board> = raw.chunks_exact(40).map(|c| {
        let r: Vec<u16> = c.chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect();
        from_rows(&r)
    }).collect();
    let mut kids = Vec::new();
    let t = std::time::Instant::now();
    let mut total = 0;
    for b in &boards {
        for p in 0..7 {
            kids.clear();
            expand(b, p, &mut kids);
            total += kids.len();
        }
    }
    let s = t.elapsed().as_secs_f64();
    println!("{} boards, {} children, {:.0} board x piece / s (1 thread)", boards.len(), total, boards.len() as f64 * 7.0 / s);
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[1]).unwrap());
    for (i, b) in boards.iter().enumerate() {
        for p in 0..7 {
            kids.clear();
            expand(b, p, &mut kids);
            for k in &kids {
                f.write_all(&(i as u32).to_le_bytes()).unwrap();
                f.write_all(&(p as u32).to_le_bytes()).unwrap();
                for r in to_rows(k) {
                    f.write_all(&r.to_le_bytes()).unwrap();
                }
            }
        }
    }
}

pub fn load_states(path: &str) -> Vec<solver::State> {
    read(path).chunks_exact(48).map(|c| {
        let r: Vec<u16> = c[..40].chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect();
        solver::State { b: from_rows(&r), hold: c[40], w: c[41..47].try_into().unwrap(), bag: c[47] }
    }).collect()
}

/// probe <states> <n> <node limit> [noprune]
fn cmd_probe(a: &[String]) {
    let st = load_states(&a[0]);
    let n: u32 = a[1].parse().unwrap();
    let feas = solver::Feas::new();
    let net = std::env::var("ORDER_NET").ok().map(|p| net::Net::load(&p));
    let mut v = solver::Solver::new(1024, &feas, net.as_ref());
    v.prune = a.len() < 4;
    v.merge = std::env::var("NOMERGE").is_err();
    if let Ok(x) = std::env::var("NET_FROM") { v.net_from = x.parse().unwrap() }
    let mut c = [0; 4];
    let t0 = std::time::Instant::now();
    for (i, s) in st.iter().enumerate() {
        let t = std::time::Instant::now();
        v.tt.clear();
        v.st = solver::Stats { nodes: 0, det: 0, cut: 0, leaf: 0, gen: 0, won: 0, stage: 0, etc: 0 };
        v.limit = a[2].parse().unwrap();
        let (l, h) = v.solve(s, n);
        c[if h - l > 1e-4 { 3 } else if l > 0.9999 { 2 } else if h < 0.0001 { 0 } else { 1 }] += 1;
        println!("{i} top {} lo {l:.5} hi {h:.5} {} nodes {} det {} cut {} leaf {} gen {} {:.2}s", 32 - s.b.iter().fold(0, |a, b| a | b).leading_zeros(),
            if v.aborted { "ABORT" } else { "ok" }, v.st.nodes, v.st.det, v.st.cut, v.st.leaf, v.st.gen, t.elapsed().as_secs_f64());
    }
    println!("SUM n {n}: zero {} mid {} one {} open {}  {:.1}s", c[0], c[1], c[2], c[3], t0.elapsed().as_secs_f64());
}

/// solve <states> <out.tsv> <threads> <table MB per thread> <seconds per layer> <max n> [first] [count]
/// One line per (state, n): index n lo hi nodes det gen seconds status. Lines already in <out> are not computed again, so
/// a stopped run continues with the same command. After a layer that did not finish, higher layers are only bounded.
fn cmd_solve(a: &[String]) {
    use std::collections::HashSet;
    use std::sync::{atomic::{AtomicUsize, Ordering}, Mutex};
    let st = load_states(&a[0]);
    let (threads, mb, secs, nmax): (usize, usize, f64, u32) = (a[2].parse().unwrap(), a[3].parse().unwrap(), a[4].parse().unwrap(), a[5].parse().unwrap());
    let first: usize = a.get(6).map_or(0, |v| v.parse().unwrap());
    let end = a.get(7).map_or(st.len(), |v| (first + v.parse::<usize>().unwrap()).min(st.len()));
    let mut done = HashSet::new();
    if let Ok(t) = std::fs::read_to_string(&a[1]) {
        for l in t.lines() { if l.ends_with("end") { done.insert(l.split('\t').next().unwrap().parse::<usize>().unwrap()); } }
    }
    let out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&a[1]).unwrap());
    let feas = solver::Feas::new();
    let net = std::env::var("ORDER_NET").ok().map(|p| net::Net::load(&p));
    let next = AtomicUsize::new(first);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let mut v = solver::Solver::new(mb, &feas, net.as_ref());
                v.etc = std::env::var("NOETC").is_err();
                v.merge = std::env::var("NOMERGE").is_err();
                v.prune = std::env::var("NOPRUNE").is_err();
                if let Ok(x) = std::env::var("NET_FROM") { v.net_from = x.parse().unwrap() }
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= end { return }
                    if done.contains(&i) { continue }
                    v.tt.clear();
                    let mut text = String::new();
                    let mut cap = 1f64;
                    let mut stop = false;
                    for n in 1..=nmax {
                        v.st = solver::Stats { nodes: 0, det: 0, cut: 0, leaf: 0, gen: 0, won: 0, stage: 0, etc: 0 };
                        let t = std::time::Instant::now();
                        v.deadline = Some(t + std::time::Duration::from_secs_f64(if stop { secs * 0.02 } else { secs }));
                        let (l, h) = v.solve(&st[i], n);
                        cap = cap.min(h);
                        stop |= v.aborted;
                        text += &format!("{i}\t{n}\t{l:.7}\t{cap:.7}\t{}\t{}\t{}\t{:.3}\t{}\t{}\t{}\n", v.st.nodes, v.st.det, v.st.gen, t.elapsed().as_secs_f64(),
                            if v.aborted { "open" } else { "exact" }, v.st.won, v.st.stage);
                    }
                    text += &format!("{i}\tend\n");
                    out.lock().unwrap().write_all(text.as_bytes()).unwrap();
                }
            });
        }
    });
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
    fn draw(&mut self, bag: u8) -> u8 {
        let k = self.next(bag.count_ones());
        (0..7u8).filter(|p| bag >> p & 1 != 0).nth(k as usize).unwrap()
    }
}

/// mc <states> <jobs.txt: "index n value" per line> <out.tsv> <games> <threads> <table MB> <seconds per decision>
/// Plays the policy of the solver with random pieces: every decision takes a move whose exact value equals the value of
/// the state. The share of games with n T-spins must agree with the value. Column 5 = decisions not solved in time.
fn cmd_mc(a: &[String]) {
    use std::sync::{atomic::{AtomicUsize, Ordering}, Mutex};
    let st = load_states(&a[0]);
    let jobs: Vec<(usize, u32, f64)> = std::fs::read_to_string(&a[1]).unwrap().lines().map(|l| {
        let f: Vec<&str> = l.split_whitespace().collect();
        (f[0].parse().unwrap(), f[1].parse().unwrap(), f[2].parse().unwrap())
    }).collect();
    let (games, threads, mb, secs): (u32, usize, usize, f64) = (a[3].parse().unwrap(), a[4].parse().unwrap(), a[5].parse().unwrap(), a[6].parse().unwrap());
    let out = Mutex::new(std::fs::File::create(&a[2]).unwrap());
    let feas = solver::Feas::new();
    let net = std::env::var("ORDER_NET").ok().map(|p| net::Net::load(&p));
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let mut v = solver::Solver::new(mb, &feas, net.as_ref());
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    if j >= jobs.len() { return }
                    let (i, n0, val) = jobs[j];
                    v.tt.clear();
                    let mut rng = Rng(0x5EED ^ (j as u64) << 32);
                    let (mut won, mut open) = (0u32, 0u32);
                    for _ in 0..games {
                        let (mut s, mut n) = (st[i], n0);
                        loop {
                            v.deadline = Some(std::time::Instant::now() + std::time::Duration::from_secs_f64(secs));
                            let (l, h) = v.solve(&s, n);
                            if v.aborted { open += 1 }
                            if h < 1e-6 { break }
                            v.aborted = false;
                            let Some((b, hold, m)) = v.best_move(&s, n, if h - l < 1e-4 { l } else { h }) else { break };
                            if m == 0 { won += 1; break }
                            let p = rng.draw(s.bag);
                            let mut w = [p; 6];
                            w[..5].copy_from_slice(&s.w[1..]);
                            s = solver::State { b, hold, w, bag: solver::bag_after(s.bag, p) };
                            n = m;
                        }
                    }
                    writeln!(out.lock().unwrap(), "{i}\t{n0}\t{val:.6}\t{:.6}\t{open}\t{games}", won as f64 / games as f64).unwrap();
                }
            });
        }
    });
}

/// play <states> <out.tsv> <games> <threads> <table MB> <nodes per proof attempt> <beam> <keep> [first] [count]
/// Lower bounds of P_1..P_5: random games of a player that follows a proof of "value = 1" once it finds one and plays a
/// beam search with the ordering net before that. Line: index games c1 c2 c3 c4 c5 (games with at least k T-spins).
fn cmd_play(a: &[String]) {
    use std::sync::{atomic::{AtomicUsize, Ordering}, Mutex};
    let st = load_states(&a[0]);
    let (games, threads, mb, nodes, beam, keep): (u32, usize, usize, u64, usize, u32) =
        (a[2].parse().unwrap(), a[3].parse().unwrap(), a[4].parse().unwrap(), a[5].parse().unwrap(), a[6].parse().unwrap(), a[7].parse().unwrap());
    let first: usize = a.get(8).map_or(0, |v| v.parse().unwrap());
    let end = a.get(9).map_or(st.len(), |v| (first + v.parse::<usize>().unwrap()).min(st.len()));
    let done: std::collections::HashSet<usize> = std::fs::read_to_string(&a[1]).unwrap_or_default().lines()
        .map(|l| l.split('\t').next().unwrap().parse().unwrap()).collect();
    let out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&a[1]).unwrap());
    let feas = solver::Feas::new();
    let net = std::env::var("ORDER_NET").ok().map(|p| net::Net::load(&p));
    let next = AtomicUsize::new(first);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let mut v = solver::Solver::new(mb, &feas, net.as_ref());
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= end { return }
                    if done.contains(&i) { continue }
                    v.tt.clear();
                    let t = std::time::Instant::now();
                    let mut rng = Rng(0x91A7 ^ (i as u64) << 32);
                    let mut c = [0u32; 6];
                    for _ in 0..games {
                        let (mut s, mut n) = (st[i], 5u32);
                        loop {
                            let mv = v.strong_move(&s, n, beam, nodes, keep);
                            let Some((b, hold, m)) = mv else { break };
                            n = m;
                            if m == 0 { break }
                            let p = rng.draw(s.bag);
                            let mut w = [p; 6];
                            w[..5].copy_from_slice(&s.w[1..]);
                            s = solver::State { b, hold, w, bag: solver::bag_after(s.bag, p) };
                        }
                        for k in 1..=5 { if 5 - n >= k { c[k as usize] += 1 } }
                    }
                    writeln!(out.lock().unwrap(), "{i}\t{games}\t{}\t{}\t{}\t{}\t{}\t{:.1}", c[1], c[2], c[3], c[4], c[5], t.elapsed().as_secs_f64()).unwrap();
                }
            });
        }
    });
}

/// check <states> <jobs.txt: "index n lo hi" per line> <out.tsv> <games> <threads> <table MB> <seconds per decision>
/// Self-check of solved values by real games (only the move generator and the reveal law are trusted):
///   strong player (`strong_move`): its share of wins is a lower bound of the value, so it must not exceed hi; hi = 0
///   means that it may never win. This tests the zeros and the upper bounds.
///   optimal policy (every decision solved again): only for lo = hi > 0; must reach the value; value 1 may never be lost.
/// Line: index n lo hi games strong_wins optimal_wins (-1 = not played) decisions_not_solved
fn cmd_check(a: &[String]) {
    use std::sync::{atomic::{AtomicUsize, Ordering}, Mutex};
    let st = load_states(&a[0]);
    let jobs: Vec<(usize, u32, f64, f64)> = std::fs::read_to_string(&a[1]).unwrap().lines().map(|l| {
        let f: Vec<&str> = l.split_whitespace().collect();
        (f[0].parse().unwrap(), f[1].parse().unwrap(), f[2].parse().unwrap(), f[3].parse().unwrap())
    }).collect();
    let (games, threads, mb, secs): (u32, usize, usize, f64) = (a[3].parse().unwrap(), a[4].parse().unwrap(), a[5].parse().unwrap(), a[6].parse().unwrap());
    let out = Mutex::new(std::fs::File::create(&a[2]).unwrap());
    let feas = solver::Feas::new();
    let net = std::env::var("ORDER_NET").ok().map(|p| net::Net::load(&p));
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let mut v = solver::Solver::new(mb, &feas, net.as_ref());
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    if j >= jobs.len() { return }
                    let (i, n0, lo, hi) = jobs[j];
                    let exact = hi - lo <= 1e-4;
                    let (mut wins, mut open) = ([0i64; 2], 0u32);
                    for policy in 0..2 {
                        if policy == 1 && !(exact && lo > 1e-4) { wins[1] = -1; continue }
                        v.tt.clear();
                        let mut rng = Rng(0xC4EC ^ (i as u64) << 32 ^ (n0 as u64) << 24 ^ (policy as u64) << 20);
                        for _ in 0..games {
                            let (mut s, mut n) = (st[i], n0);
                            loop {
                                let mv = if policy == 0 {
                                    v.deadline = None;
                                    v.strong_move(&s, n, 64, 20000, 2)
                                } else {
                                    v.deadline = Some(std::time::Instant::now() + std::time::Duration::from_secs_f64(secs));
                                    let (l, h) = v.solve(&s, n);
                                    if v.aborted { open += 1 }
                                    v.aborted = false;
                                    if h < 1e-6 { break }
                                    if l > 1. - 1e-6 { v.proven_move(&s, n) } else { v.best_move(&s, n, if h - l < 1e-4 { l } else { h }) }
                                };
                                let Some((b, hold, m)) = mv else { break };
                                if m == 0 { wins[policy] += 1; break }
                                let p = rng.draw(s.bag);
                                let mut w = [p; 6];
                                w[..5].copy_from_slice(&s.w[1..]);
                                s = solver::State { b, hold, w, bag: solver::bag_after(s.bag, p) };
                                n = m;
                            }
                        }
                    }
                    writeln!(out.lock().unwrap(), "{i}\t{n0}\t{lo:.7}\t{hi:.7}\t{games}\t{}\t{}\t{open}", wins[0], wins[1]).unwrap();
                }
            });
        }
    });
}

/// time <states>: cost of the building blocks on the children of real states
fn cmd_time(a: &[String]) {
    let st = load_states(&a[0]);
    let net = net::Net::load(&std::env::var("ORDER_NET").unwrap());
    let mut kids = Vec::new();
    let t = std::time::Instant::now();
    for s in &st { for p in 0..7 { expand(&s.b, p, &mut kids) } }
    let e = t.elapsed().as_secs_f64();
    println!("expand {:.0} ns per board x piece, {} children", e * 1e9 / (7 * st.len()) as f64, kids.len());
    let run = |name: &str, f: &dyn Fn(&Board) -> u64| {
        let t = std::time::Instant::now();
        let mut z = 0u64;
        for k in &kids { z = z.wrapping_add(f(k)) }
        println!("{name} {:.0} ns ({z})", t.elapsed().as_secs_f64() * 1e9 / kids.len() as f64);
    };
    run("open_cells", &|b| solver::open_cells(b)[3] as u64);
    run("canonical", &|b| solver::canonical(b)[3] as u64);
    run("room", &|b| solver::room(b)[0] as u64);
    run("spins", &|b| solver::spins(b) as u64);
    run("net board", &|b| net.board(b)[0].to_bits() as u64);
    let base = net.board(&kids[0]);
    run("net finish", &|b| net.finish(&base, &base, 1 + (b[0] & 3)).to_bits() as u64);
}

/// netcheck <net> <file of (20 u16 rows, hold, 5 queue, bag, pad) records> -> logits
fn cmd_netcheck(a: &[String]) {
    let n = net::Net::load(&a[0]);
    for c in read(&a[1]).chunks_exact(48) {
        let r: Vec<u16> = c[..40].chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect();
        let w: Vec<u8> = c[41..46].iter().copied().take_while(|&p| p < 7).collect();
        let o = n.logits(&from_rows(&r), c[40], &w, c[46]);
        println!("{:.5} {:.5} {:.5} {:.5} {:.5}", o[0], o[1], o[2], o[3], o[4]);
    }
}

/// lazy <states> <n> <seconds> <table MB> <first> <count> <k list, e.g. 1,2,3,6> [widths, e.g. 1,2,3,5]
fn cmd_lazy(a: &[String]) {
    let st = load_states(&a[0]);
    let n: u32 = a[1].parse().unwrap();
    let secs: f64 = a[2].parse().unwrap();
    let mb: usize = a[3].parse().unwrap();
    let (first, count): (usize, usize) = (a[4].parse().unwrap(), a[5].parse().unwrap());
    let ks: Vec<usize> = a[6].split(',').map(|x| x.parse().unwrap()).collect();
    let wds: Vec<u8> = a.get(7).map_or(vec![1, 2, 3, 5], |x| x.split(',').map(|x| x.parse().unwrap()).collect());
    let feas = solver::Feas::new();
    let net = std::env::var("ORDER_NET").ok().map(|p| net::Net::load(&p));
    let mut v = solver::Solver::new(256, &feas, net.as_ref());
    v.lt = solver::Lt::new(mb);
    v.use_hist = std::env::var("HIST").is_ok();
    if let Ok(x) = std::env::var("NET_FROM") { v.net_from = x.parse().unwrap() }
    for i in first..(first + count).min(st.len()) {
        let s = &st[i];
        let top = 32 - s.b.iter().fold(0, |a, b| a | b).leading_zeros();
        let mut line = format!("{i} top {top}");
        for &k in &ks {
            v.tt.clear();
            v.lt.clear();
            v.hist.iter_mut().for_each(|x| *x = 0);
            v.st = solver::Stats { nodes: 0, det: 0, cut: 0, leaf: 0, gen: 0, won: 0, stage: 0, etc: 0 };
            let t = std::time::Instant::now();
            v.deadline = Some(t + std::time::Duration::from_secs_f64(secs));
            let stages: Vec<(usize, u8)> = wds.iter().map(|&w| (k, w)).collect();
            let r = v.lazy(s, n, &stages);
            line += &format!(" | k{k} {} {:.2}s n{} d{} e{} u{}", match r { Some((_, w)) => format!("WIN w{w}"), None => if v.aborted { "open".into() } else { "fail".into() } },
                t.elapsed().as_secs_f64(), v.st.nodes, v.st.det, v.st.etc, v.lt.used);
        }
        println!("{line}");
    }
}

/// dfpn <states> <n> <seconds> <table MB> <first> <count>   env: PN_BASE, SPLIT_PEN, KMIN, NOHIST, NET_FROM
fn cmd_dfpn(a: &[String]) {
    let st = load_states(&a[0]);
    let n: u32 = a[1].parse().unwrap();
    let secs: f64 = a[2].parse().unwrap();
    let mb: usize = a[3].parse().unwrap();
    let (first, count): (usize, usize) = (a[4].parse().unwrap(), a[5].parse().unwrap());
    let feas = solver::Feas::new();
    let net = std::env::var("ORDER_NET").ok().map(|p| net::Net::load(&p));
    let mut v = solver::Solver::new(256, &feas, net.as_ref());
    v.pt = solver::Pt::new(mb);
    v.use_hist = std::env::var("HIST").is_ok();
    let env = |k: &str, d: f64| std::env::var(k).ok().map_or(d, |x| x.parse().unwrap());
    v.pn_base = env("PN_BASE", 3.);
    v.split_pen = env("SPLIT_PEN", 2.) as u32;
    v.kmin = env("KMIN", 1.) as usize;
    v.net_from = env("NET_FROM", 3.) as usize;
    let mut c = [0; 3];
    for i in first..(first + count).min(st.len()) {
        let s = &st[i];
        let top = 32 - s.b.iter().fold(0, |a, b| a | b).leading_zeros();
        v.tt.clear();
        v.pt.clear();
        v.hist.iter_mut().for_each(|x| *x = 0);
        v.st = solver::Stats { nodes: 0, det: 0, cut: 0, leaf: 0, gen: 0, won: 0, stage: 0, etc: 0 };
        let t = std::time::Instant::now();
        v.deadline = Some(t + std::time::Duration::from_secs_f64(secs));
        let r = v.dfpn(s, n);
        c[match r { Some(true) => 0, Some(false) => 1, None => 2 }] += 1;
        println!("{i} top {top} n{n} {} {:.2}s nodes {} det {} used {}", match r { Some(true) => "ONE", Some(false) => "BELOW", None => "open" },
            t.elapsed().as_secs_f64(), v.st.nodes, v.st.det, v.pt.used);
    }
    println!("SUM n {n}: one {} below {} open {}", c[0], c[1], c[2]);
}

fn bag_env(g: &mut bag::Bag) {
    let env = |k: &str, d: f64| std::env::var(k).ok().map_or(d, |x| x.parse().unwrap());
    if let Ok(x) = std::env::var("SCHED") {
        g.sched = x.split(',').map(|t| { let v: Vec<usize> = t.split('x').map(|y| y.parse().unwrap()).collect(); (v[0], v[1]) }).collect();
    }
    g.max_kids = env("KIDS", g.max_kids as f64) as usize;
    g.tol = env("TOL", g.tol);
    g.theta = env("THETA", g.theta);
    if let Ok(x) = std::env::var("THETAS") { g.thetas = x.split(',').map(|t| t.parse().unwrap()).collect() }
    g.lazy_n = env("LAZY_N", g.lazy_n as f64) as u32;
    g.lazy_nodes[0] = env("LAZY1", g.lazy_nodes[0] as f64) as u64;
    g.lazy_nodes[1] = env("LAZY2", g.lazy_nodes[1] as f64) as u64;
    g.lazy_nodes[2] = env("LAZY3", g.lazy_nodes[2] as f64) as u64;
    g.root_beam = env("ROOT_BEAM", g.root_beam as f64) as usize;
    g.prior_scale = env("PRIOR", g.prior_scale as f64) as f32;
    g.keep_pct = env("KEEP_PCT", g.keep_pct as f64) as usize;
    g.verbose = env("VERBOSE", 0.) as u32;
}

/// bagv <states> <n> <seconds> <first> <count> [real]: lower bound of P_n by bag-synchronous plan certificates.
/// Without `real` the queue is ignored (the board is taken as the start of a bag with an unknown order).
/// env: SCHED (e.g. 48x2,160x4), KIDS, TOL, THETA, LAZY_N, LAZY1, LAZY2, ROOT_BEAM, CANDS, VERBOSE, LT_MB
fn cmd_bagv(a: &[String]) {
    let st = load_states(&a[0]);
    let n: u32 = a[1].parse().unwrap();
    let secs: f64 = a[2].parse().unwrap();
    let (first, count): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let real = a.len() > 5;
    let feas = solver::Feas::new();
    let net = std::env::var("ORDER_NET").ok().map(|p| net::Net::load(&p));
    let env = |k: &str, d: f64| std::env::var(k).ok().map_or(d, |x| x.parse().unwrap());
    let mut v = solver::Solver::new(256, &feas, net.as_ref());
    v.lt = solver::Lt::new(env("LT_MB", 512.) as usize);
    for i in first..(first + count).min(st.len()) {
        let s = &st[i];
        let top = 32 - s.b.iter().fold(0, |a, b| a | b).leading_zeros();
        v.tt.clear();
        v.lt.clear();
        let mut g = bag::Bag::new(&mut v);
        bag_env(&mut g);
        let t = std::time::Instant::now();
        g.deadline = Some(t + std::time::Duration::from_secs_f64(secs));
        let lo = if real { g.root(s, n, env("CANDS", 3.) as usize).0 } else { g.eval(&s.b, s.hold, n, 0, None, 1.) };
        println!("{i} top {top} hold {} n{n} lo {lo:.5} {} {:.2}s evals {} beams {} plans {} covers {} hits {} memo {} oracle {}/{} passes {} t beam {:.1} cover {:.1} oracle {:.1}", s.hold, if g.aborted { "ABORT" } else { "ok" },
            t.elapsed().as_secs_f64(), g.st.evals, g.st.beams, g.st.plans, g.st.covers, g.st.hits, g.memo.len(), g.st.oracle_ok, g.st.oracle, g.passes, g.st.t_beam, g.st.t_cover, g.st.t_oracle);
    }
}

/// bagrun <states> <out.tsv> <seconds> <max n> <games> <first> <count> [min n]
/// Per (state, n): lower bound by a bag-synchronous certificate, then <games> random games of the certificate policy,
/// every move checked with the move generator. Line: index n lo status seconds games wins losses illegal lostproof evals memo
fn cmd_bagrun(a: &[String]) {
    use std::io::Write;
    let st = load_states(&a[0]);
    let secs: f64 = a[2].parse().unwrap();
    let nmax: u32 = a[3].parse().unwrap();
    let games: u32 = a[4].parse().unwrap();
    let (first, count): (usize, usize) = (a[5].parse().unwrap(), a[6].parse().unwrap());
    let nmin: u32 = a.get(7).map_or(1, |x| x.parse().unwrap());
    let done: std::collections::HashSet<(usize, u32)> = std::fs::read_to_string(&a[1]).unwrap_or_default().lines()
        .map(|l| { let f: Vec<&str> = l.split('\t').collect(); (f[0].parse().unwrap(), f[1].parse().unwrap()) }).collect();
    let mut out = std::fs::OpenOptions::new().create(true).append(true).open(&a[1]).unwrap();
    let feas = solver::Feas::new();
    let net = std::env::var("ORDER_NET").ok().map(|p| net::Net::load(&p));
    let env = |k: &str, d: f64| std::env::var(k).ok().map_or(d, |x| x.parse().unwrap());
    let mut v = solver::Solver::new(256, &feas, net.as_ref());
    v.lt = solver::Lt::new(env("LT_MB", 512.) as usize);
    for i in first..(first + count).min(st.len()) {
        let s = &st[i];
        for n in nmin..=nmax {
            if done.contains(&(i, n)) { continue }
            v.tt.clear();
            v.lt.clear();
            let mut g = bag::Bag::new(&mut v);
            bag_env(&mut g);
            let t = std::time::Instant::now();
            g.deadline = Some(t + std::time::Duration::from_secs_f64(secs * (n.max(3) - 1) as f64 / 2.));
            let (lo, cert) = g.root(s, n, env("CANDS", 3.) as usize);
            let (ab, el) = (g.aborted, t.elapsed().as_secs_f64());
            g.deadline = None;
            g.aborted = false;
            let mut c = [0u32; 4];
            if let Some(cert) = &cert {
                let mut rng = bag::Rng(0xBA6 ^ (i as u64) << 32 ^ (n as u64) << 20);
                for _ in 0..games {
                    c[match g.play(s, n, cert, &mut rng) { bag::Outcome::Win => 0, bag::Outcome::Loss => 1, bag::Outcome::Illegal => 2, bag::Outcome::LostProof => 3 }] += 1;
                }
            }
            writeln!(out, "{i}\t{n}\t{lo:.6}\t{}\t{el:.2}\t{games}\t{}\t{}\t{}\t{}\t{}\t{}", if ab { "open" } else { "done" }, c[0], c[1], c[2], c[3], g.st.evals, g.memo.len()).unwrap();
        }
    }
}

/// freeub <states> <out.tsv> <nodes per relaxed search> <depth> <first> <count>: upper bounds by the order-free relaxation.
/// Line: index n hi seconds
fn cmd_freeub(a: &[String]) {
    use std::io::Write;
    let st = load_states(&a[0]);
    let budget: u64 = a[2].parse().unwrap();
    let depth: u32 = a[3].parse().unwrap();
    let (first, count): (usize, usize) = (a[4].parse().unwrap(), a[5].parse().unwrap());
    let mut out = std::fs::File::create(&a[1]).unwrap();
    let feas = solver::Feas::new();
    let net = std::env::var("ORDER_NET").ok().map(|p| net::Net::load(&p));
    let mut v = solver::Solver::new(64, &feas, net.as_ref());
    for i in first..(first + count).min(st.len()) {
        let mut f = free::Free::new();
        let mut cap = 1f64;
        for n in 1..=5 {
            let t = std::time::Instant::now();
            if cap > 0. { cap = cap.min(f.upper(&mut v, &st[i], n, depth, budget)) }
            writeln!(out, "{i}\t{n}\t0\t{cap:.6}\t{:.2}", t.elapsed().as_secs_f64()).unwrap();
        }
    }
}

/// relaxub <states> <out.tsv> <seconds per layer> <max depth> <first> <count>: upper bounds by the unordered-queue
/// relaxation, depth 1, 2, ... until the time is over. Line: index n 0 hi seconds depth nodes
fn cmd_relaxub(a: &[String]) {
    use std::io::Write;
    let st = load_states(&a[0]);
    let secs: f64 = a[2].parse().unwrap();
    let dmax: u32 = a[3].parse().unwrap();
    let (first, count): (usize, usize) = (a[4].parse().unwrap(), a[5].parse().unwrap());
    let mut out = std::fs::OpenOptions::new().create(true).append(true).open(&a[1]).unwrap();
    let lim: u64 = std::env::var("RELAX_NODES").ok().map_or(40_000, |x| x.parse().unwrap());
    let only: Option<Vec<usize>> = std::env::var("ONLY").ok().map(|p| std::fs::read_to_string(p).unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect());
    let nmax: u32 = std::env::var("NMAX").ok().map_or(5, |x| x.parse().unwrap());
    for i in first..(first + count).min(st.len()) {
        if only.as_ref().is_some_and(|o| !o.contains(&i)) { continue }
        let mut cap = 1f64;
        for n in 1..=nmax {
            let t = std::time::Instant::now();
            let mut r = relax::Relax::new();
            if let Ok(x) = std::env::var("LEAF") { r.leaf_budget = x.parse().unwrap() }
            let (mut depth, mut nodes) = (0, 0);
            for d in 0..=dmax {
                if cap <= 0. { break }
                let h = r.upper(&st[i], n, d, lim);
                if !r.aborted { cap = cap.min(h); depth = d }
                nodes = r.nodes;
                if r.aborted || t.elapsed().as_secs_f64() > secs { break }
            }
            writeln!(out, "{i}\t{n}\t0\t{cap:.6}\t{:.2}\t{depth}\t{nodes}", t.elapsed().as_secs_f64()).unwrap();
        }
    }
}

/// mirrorcheck <states> <count>: is the move generator symmetric under left-right mirroring (J<->L, S<->Z)?
fn cmd_mirrorcheck(a: &[String]) {
    let st = load_states(&a[0]);
    let n: usize = a[1].parse().unwrap();
    let (mut pairs, mut bad, mut kids) = (0u64, 0u64, 0u64);
    let (mut x, mut y) = (Vec::new(), Vec::new());
    let mut shown = 0;
    for s in st.iter().take(n) {
        let mb = bag::mirror_board(&s.b);
        for p in 0..7u8 {
            x.clear();
            y.clear();
            expand(&s.b, p as usize, &mut x);
            expand(&mb, bag::mirror_piece(p) as usize, &mut y);
            let mut xm: Vec<Board> = x.iter().map(bag::mirror_board).collect();
            xm.sort_unstable();
            y.sort_unstable();
            pairs += 1;
            kids += xm.len() as u64;
            if xm != y {
                bad += 1;
                if shown < 5 { shown += 1; println!("differs: piece {p} top {} children {} vs {}", 32 - s.b.iter().fold(0, |a, b| a | b).leading_zeros(), xm.len(), y.len()) }
            }
        }
    }
    println!("board x piece {pairs}, children {kids}, mirrored sets differ {bad}");
}

/// tablebuild <roots.bin> <out.ptf> <seconds> <max n> <first> <count>: certificates V_n(board, hold), n = 1..max n, for
/// every root (queue of the record ignored) and for every board the certified plans lead to. Time per root and layer:
/// <seconds> x max(n - 1, 2) / 2. Log line per (root, n): index n lo seconds entries
fn cmd_tablebuild(a: &[String]) {
    let st = load_states(&a[0]);
    let secs: f64 = a[2].parse().unwrap();
    let nmax: u32 = a[3].parse().unwrap();
    let (first, count): (usize, usize) = (a[4].parse().unwrap(), a[5].parse().unwrap());
    let feas = solver::Feas::new();
    let net = std::env::var("ORDER_NET").ok().map(|p| net::Net::load(&p));
    let env = |k: &str, d: f64| std::env::var(k).ok().map_or(d, |x| x.parse().unwrap());
    let mut v = solver::Solver::new(256, &feas, net.as_ref());
    v.lt = solver::Lt::new(env("LT_MB", 512.) as usize);
    let mut g = bag::Bag::new(&mut v);
    bag_env(&mut g);
    let t0 = std::time::Instant::now();
    for i in first..(first + count).min(st.len()) {
        for n in 1..=nmax {
            let t = std::time::Instant::now();
            let lo = g.solve_node(&st[i].b, st[i].hold, n, secs * (n.max(3) - 1) as f64 / 2.);
            println!("{i}\t{n}\t{lo:.6}\t{:.2}\t{}", t.elapsed().as_secs_f64(), g.memo.len());
        }
        if (i - first) % 5 == 4 { g.save(&a[1]) }
    }
    g.save(&a[1]);
    eprintln!("entries {} seconds {:.0}", g.memo.len(), t0.elapsed().as_secs_f64());
}

fn table_load<'a, 'b>(g: &mut bag::Bag<'a, 'b>, files: &[String]) {
    for f in files { g.load(f) }
}

/// tableexport <out.ptb> <table.ptf ...>: slim runtime table and statistics.
fn cmd_tableexport(a: &[String]) {
    let feas = solver::Feas::new();
    let mut v = solver::Solver::new(16, &feas, None);
    let mut g = bag::Bag::new(&mut v);
    table_load(&mut g, &a[1..]);
    let (n, maps) = g.export(&a[0]);
    let mut c = [[0u32; 4]; 6];
    for (k, m) in &g.memo {
        let r = &mut c[k.2 as usize];
        r[0] += 1;
        r[1] += (m.lo >= 0.995) as u32;
        r[2] += m.lazy as u32;
        r[3] += (m.lo >= 0.999999) as u32;
    }
    println!("entries {n} with bitmap {maps} bytes {}", std::fs::metadata(&a[0]).unwrap().len());
    for n in 1..6 { println!("n {n}: entries {} value >= 0.995 {} lazy proofs {} value 1 {}", c[n][0], c[n][1], c[n][2], c[n][3]) }
}

/// tablequery <states> <out.tsv> <games> <beam width> <first> <count> <table.ptf ...>
/// Line: index n lo milliseconds table_hits games wins losses illegal lostproof
fn cmd_tablequery(a: &[String]) {
    use std::io::Write;
    let st = load_states(&a[0]);
    let games: u32 = a[2].parse().unwrap();
    let width: usize = a[3].parse().unwrap();
    let (first, count): (usize, usize) = (a[4].parse().unwrap(), a[5].parse().unwrap());
    let mut out = std::fs::File::create(&a[1]).unwrap();
    let feas = solver::Feas::new();
    let net = std::env::var("ORDER_NET").ok().map(|p| net::Net::load(&p));
    let mut v = solver::Solver::new(64, &feas, net.as_ref());
    v.lt = solver::Lt::new(256);
    let mut g = bag::Bag::new(&mut v);
    table_load(&mut g, &a[6..]);
    g.use_mirror = std::env::var("NOMIRROR").is_err();
    eprintln!("table entries {}", g.memo.len());
    for i in first..(first + count).min(st.len()) {
        for n in 1..=5 {
            let t = std::time::Instant::now();
            let (lo, cert, hits) = g.query(&st[i], n, width);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let mut c = [0u32; 4];
            if lo > 0. {
                if let Some(cert) = &cert {
                    let mut rng = bag::Rng(0x7AB ^ (i as u64) << 32 ^ (n as u64) << 20);
                    for _ in 0..games {
                        c[match g.play(&st[i], n, cert, &mut rng) { bag::Outcome::Win => 0, bag::Outcome::Loss => 1, bag::Outcome::Illegal => 2, bag::Outcome::LostProof => 3 }] += 1;
                    }
                }
            }
            writeln!(out, "{i}\t{n}\t{lo:.6}\t{ms:.2}\t{hits}\t{}\t{}\t{}\t{}\t{}", if lo > 0. { games } else { 0 }, c[0], c[1], c[2], c[3]).unwrap();
        }
    }
}

/// ivl <states> <out.tsv> <threads> <table MB> <n> <method: old|new> <budgets, e.g. 0.25,1,10,60> [index file]
/// Bounds of P_n after each time budget (cumulative, tables kept between budgets). Line: index n budget lo hi seconds nodes
fn cmd_ivl(a: &[String]) {
    use std::sync::{atomic::{AtomicUsize, Ordering}, Mutex};
    let st = load_states(&a[0]);
    let (threads, mb, n): (usize, usize, u32) = (a[2].parse().unwrap(), a[3].parse().unwrap(), a[4].parse().unwrap());
    let newm = a[5] == "new";
    let budgets: Vec<f64> = a[6].split(',').map(|x| x.parse().unwrap()).collect();
    let idx: Vec<usize> = match a.get(7) { Some(p) => std::fs::read_to_string(p).unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect(), None => (0..st.len()).collect() };
    let done: std::collections::HashSet<usize> = std::fs::read_to_string(&a[1]).unwrap_or_default().lines().filter(|l| l.ends_with("end")).map(|l| l.split('\t').next().unwrap().parse().unwrap()).collect();
    let out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&a[1]).unwrap());
    let feas = solver::Feas::new();
    let net = std::env::var("ORDER_NET").ok().map(|p| net::Net::load(&p));
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let mut v = solver::Solver::new(mb, &feas, net.as_ref());
                if let Ok(x) = std::env::var("ATTEMPT") { v.attempt = x.parse().unwrap() }
                if let Ok(x) = std::env::var("TARGET") { v.target = x.parse().unwrap() }
                if let Ok(x) = std::env::var("UB_SHARE") { v.ub_share = x.parse().unwrap() }
                if let Ok(x) = std::env::var("LEAF_FREE") { v.leaf_free = x.parse().unwrap() }
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    if j >= idx.len() { return }
                    let i = idx[j];
                    if done.contains(&i) { continue }
                    v.tt.clear();
                    v.ubm.clear();
                    v.free = free::Free::new();
                    v.ub_depth = 0;
                    v.ub_hi = 1.;
                    v.st = solver::Stats { nodes: 0, det: 0, cut: 0, leaf: 0, gen: 0, won: 0, stage: 0, etc: 0 };
                    let t = std::time::Instant::now();
                    let mut text = String::new();
                    let (mut lo, mut hi) = (0f64, 1f64);
                    for &b in &budgets {
                        if hi - lo > 1e-5 {
                            v.deadline = Some(t + std::time::Duration::from_secs_f64(b));
                            let (l, h) = if newm { v.solve_new(&st[i], n) } else { v.solve(&st[i], n) };
                            lo = lo.max(l);
                            hi = hi.min(h);
                        }
                        text += &format!("{i}\t{n}\t{b}\t{lo:.7}\t{hi:.7}\t{:.3}\t{}\n", t.elapsed().as_secs_f64(), v.st.nodes + v.st.det);
                    }
                    text += &format!("{i}\tend\n");
                    out.lock().unwrap().write_all(text.as_bytes()).unwrap();
                }
            });
        }
    });
}

/// killer <states> <index> <n> <seconds per child>: the root matrix (move x reveal) solved child by child with the old solver.
fn cmd_killer(a: &[String]) {
    let st = load_states(&a[0]);
    let i: usize = a[1].parse().unwrap();
    let n: u32 = a[2].parse().unwrap();
    let secs: f64 = a[3].parse().unwrap();
    let feas = solver::Feas::new();
    let net = std::env::var("ORDER_NET").ok().map(|p| net::Net::load(&p));
    let mut v = solver::Solver::new(1024, &feas, net.as_ref());
    let ch = v.root_children(&st[i], n);
    println!("state {i} moves {}", ch.len());
    let t0 = std::time::Instant::now();
    let mut rows: Vec<Vec<(f64, f64, f64)>> = Vec::new();
    for (_, _, mn, kids) in &ch {
        let mut r = Vec::new();
        for (_, c) in kids {
            let t = std::time::Instant::now();
            let (l, h) = if *mn == 0 { (1., 1.) } else {
                v.deadline = Some(t + std::time::Duration::from_secs_f64(secs));
                v.solve(c, *mn)
            };
            r.push((l, h, t.elapsed().as_secs_f64()));
        }
        rows.push(r);
    }
    let k = rows[0].len();
    for (j, r) in rows.iter().enumerate() {
        println!("m{j:02} n{} lo {:.3} hi {:.3} | {}", ch[j].2, r.iter().map(|x| x.0).sum::<f64>() / k as f64, r.iter().map(|x| x.1).sum::<f64>() / k as f64,
            r.iter().map(|x| if x.1 - x.0 < 1e-4 { format!("{:.2}", x.0) } else { format!("{:.1}-{:.1}", x.0, x.1) }).collect::<Vec<_>>().join(" "));
    }
    for c in 0..k {
        println!("reveal {}: max hi {:.3} zeros {} ones {} open {} seconds {:.1}", ch[0].3[c].0, rows.iter().map(|r| r[c].1).fold(0., f64::max), rows.iter().filter(|r| r[c].1 < 1e-4).count(),
            rows.iter().filter(|r| r[c].0 > 1. - 1e-4).count(), rows.iter().filter(|r| r[c].1 - r[c].0 > 1e-4).count(), rows.iter().map(|r| r[c].2).sum::<f64>());
    }
    println!("root: lo {:.4} hi {:.4} total {:.1}s", rows.iter().map(|r| r.iter().map(|x| x.0).sum::<f64>() / k as f64).fold(0., f64::max),
        rows.iter().map(|r| r.iter().map(|x| x.1).sum::<f64>() / k as f64).fold(0., f64::max), t0.elapsed().as_secs_f64());
}

/// wildub <states> <out.tsv> <n> <budgets> <index file>: upper bound by the T-timing relaxation, deepened until each budget.
/// Line (ivl format): index n budget 0 hi seconds depth
fn cmd_wildub(a: &[String]) {
    use std::io::Write;
    let st = load_states(&a[0]);
    let n: u32 = a[2].parse().unwrap();
    let budgets: Vec<f64> = a[3].split(',').map(|x| x.parse().unwrap()).collect();
    let idx: Vec<usize> = std::fs::read_to_string(&a[4]).unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
    let mut out = std::fs::File::create(&a[1]).unwrap();
    // optional lower bounds (lines: index n lo ...): the search only has to show "not above lo + 0.004"
    let los: std::collections::HashMap<(usize, u32), f64> = a.get(5).map_or(Default::default(), |p| std::fs::read_to_string(p).unwrap().lines()
        .map(|l| { let f: Vec<&str> = l.split('\t').collect(); ((f[0].parse().unwrap(), f[1].parse().unwrap()), f[2].parse().unwrap()) }).collect());
    for &i in &idx {
        let alpha = los.get(&(i, n)).map_or(-1., |l| l + 0.004);
        let mut w = wild::Wild::new();
        let t = std::time::Instant::now();
        let (mut hi, mut d) = (1f64, std::env::var("WILD_D0").ok().map_or(0u32, |x| x.parse().unwrap()));
        for &b in &budgets {
            w.deadline = Some(t + std::time::Duration::from_secs_f64(b));
            while d <= 60 && hi > 0. {
                match w.upper(&st[i], n, d, alpha) { Some(h) => { hi = hi.min(h); d += 1 } None => break }
            }
            writeln!(out, "{i}\t{n}\t{b}\t0.0000000\t{hi:.7}\t{:.3}\t{d}", t.elapsed().as_secs_f64()).unwrap();
        }
        writeln!(out, "{i}\tend").unwrap();
    }
}

/// longest <states> <index file> <cap> <nodes>: geometric room (non-T pieces placeable without a T-spin) against the cell count
fn cmd_longest(a: &[String]) {
    let st = load_states(&a[0]);
    let idx: Vec<usize> = std::fs::read_to_string(&a[1]).unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
    let (cap, budget): (u8, u64) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    for &i in &idx {
        let t = std::time::Instant::now();
        let mut l = wild::Longest::new();
        let m = l.run(&st[i].b, cap, budget);
        println!("{i} cell room {:?} longest {:?} nodes {} {:.2}s", solver::room(&st[i].b), m, l.nodes, t.elapsed().as_secs_f64());
    }
}

/// label <states> <out.tsv> <threads>: exact / interval labels P_1..P_3 of each state (max form, full visible queue).
/// Old solver 2 / 6 / 20 s, then a plan certificate (8 / 15 s) for the lower bound of an open P_2 / P_3.
/// Line: index n lo hi seconds; "index end" closes a state. Resumes from the file; stops when a file STOP exists.
fn cmd_label(a: &[String]) {
    use std::sync::{atomic::{AtomicUsize, Ordering}, Mutex};
    let st = load_states(&a[0]);
    let threads: usize = a[2].parse().unwrap();
    let done: std::collections::HashSet<usize> = std::fs::read_to_string(&a[1]).unwrap_or_default().lines().filter(|l| l.ends_with("end")).map(|l| l.split('\t').next().unwrap().parse().unwrap()).collect();
    let out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&a[1]).unwrap());
    let feas = solver::Feas::new();
    let net = std::env::var("ORDER_NET").ok().map(|p| net::Net::load(&p));
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let mut v = solver::Solver::new(384, &feas, net.as_ref());
                v.lt = solver::Lt::new(128);
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= st.len() || std::path::Path::new("STOP").exists() { return }
                    if done.contains(&i) { continue }
                    v.tt.clear();
                    let mut text = String::new();
                    let mut cap = 1f64;
                    let mut res = [(0f64, 1f64, 0f64); 3];
                    for n in 1..=3u32 {
                        let t = std::time::Instant::now();
                        v.st = solver::Stats { nodes: 0, det: 0, cut: 0, leaf: 0, gen: 0, won: 0, stage: 0, etc: 0 };
                        // tall boards (lowest column >= 12) are where values below 1 are: longer for P_1 and P_2 there
                        let lowc = st[i].b.iter().map(|c| 32 - c.leading_zeros()).min().unwrap();
                        let secs = if lowc >= 12 { [10., 60., 20.] } else { [2., 6., 20.] };
                        v.deadline = Some(t + std::time::Duration::from_secs_f64(secs[n as usize - 1]));
                        let (l, h) = v.solve(&st[i], n);
                        cap = cap.min(h);
                        res[n as usize - 1] = (l, cap, 0.);
                        v.aborted = false;
                        v.deadline = None;
                        if cap - l > 1e-5 && n >= 2 {
                            v.lt.clear();
                            let mut g = bag::Bag::new(&mut v);
                            g.lazy_nodes = [50_000, 100_000, 0, 0, 0];
                            g.deadline = Some(std::time::Instant::now() + std::time::Duration::from_secs_f64(if n == 2 { 8. } else { 15. }));
                            let (lo, _) = g.root(&st[i], n, 3);
                            if lo > res[n as usize - 1].0 { res[n as usize - 1].0 = lo.min(cap) }
                        }
                        v.aborted = false;
                        v.deadline = None;
                        res[n as usize - 1].2 = t.elapsed().as_secs_f64();
                    }
                    // P_n >= P_(n+1)
                    for n in (0..2).rev() { if res[n + 1].0 > res[n].0 { res[n].0 = res[n + 1].0 } }
                    for n in 0..3 { text += &format!("{i}\t{}\t{:.7}\t{:.7}\t{:.2}\n", n + 1, res[n].0, res[n].1, res[n].2) }
                    text += &format!("{i}\tend\n");
                    out.lock().unwrap().write_all(text.as_bytes()).unwrap();
                }
            });
        }
    });
}

/// labelw <states> <out.tsv> <threads>: W-form labels. Record: rows, hold (+8 = lock), queue of 5 in the first five queue
/// bytes (the 6th byte is ignored), bag byte = set the 6th piece is drawn from. W_n = mean over that piece r of P_n of the
/// state with queue [q1..q5, r]; all reveals share one table. Per reveal: old solver 1 / 3 / 8 s, plan certificate 5 s for an
/// open P_2 / P_3. Line: index n lo hi seconds then "r:lo:hi" per reveal; "index end" closes a state. Resumes; STOPW stops.
fn cmd_labelw(a: &[String]) {
    use std::sync::{atomic::{AtomicUsize, Ordering}, Mutex};
    let st = load_states(&a[0]);
    let threads: usize = a[2].parse().unwrap();
    let done: std::collections::HashSet<usize> = std::fs::read_to_string(&a[1]).unwrap_or_default().lines().filter(|l| l.ends_with("end")).map(|l| l.split('\t').next().unwrap().parse().unwrap()).collect();
    let out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&a[1]).unwrap());
    let feas = solver::Feas::new();
    let net = std::env::var("ORDER_NET").ok().map(|p| net::Net::load(&p));
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let mut v = solver::Solver::new(384, &feas, net.as_ref());
                v.lt = solver::Lt::new(128);
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= st.len() || std::path::Path::new("STOPW").exists() { return }
                    if done.contains(&i) { continue }
                    let s0 = st[i];
                    if s0.bag == 0 || s0.bag > 127 || s0.w[..5].iter().any(|p| *p > 6) { continue }
                    v.tt.clear();
                    let mut text = String::new();
                    let mut cap = [1f64; 7];
                    for n in 1..=3u32 {
                        let t = std::time::Instant::now();
                        let (mut slo, mut shi) = (0f64, 0f64);
                        let mut per = String::new();
                        for r in 0..7u8 {
                            if s0.bag >> r & 1 == 0 { continue }
                            let mut w = s0.w;
                            w[5] = r;
                            let s = solver::State { b: s0.b, hold: s0.hold, w, bag: solver::bag_after(s0.bag, r) };
                            v.deadline = Some(std::time::Instant::now() + std::time::Duration::from_secs_f64([1., 3., 8.][n as usize - 1]));
                            let (mut l, h) = v.solve(&s, n);
                            let h = h.min(cap[r as usize]);
                            cap[r as usize] = h;
                            v.aborted = false;
                            v.deadline = None;
                            if h - l > 1e-5 && n >= 2 {
                                v.lt.clear();
                                let mut g = bag::Bag::new(&mut v);
                                g.lazy_nodes = [50_000, 100_000, 0, 0, 0];
                                g.deadline = Some(std::time::Instant::now() + std::time::Duration::from_secs_f64(5.));
                                let (lo, _) = g.root(&s, n, 3);
                                if lo > l { l = lo.min(h) }
                            }
                            v.aborted = false;
                            v.deadline = None;
                            slo += l;
                            shi += h;
                            per += &format!("\t{r}:{l:.6}:{h:.6}");
                        }
                        let k = s0.bag.count_ones() as f64;
                        text += &format!("{i}\t{n}\t{:.7}\t{:.7}\t{:.2}{per}\n", slo / k, shi / k, t.elapsed().as_secs_f64());
                    }
                    text += &format!("{i}\tend\n");
                    out.lock().unwrap().write_all(text.as_bytes()).unwrap();
                }
            });
        }
    });
}

/// inject <states> <out.tsv> <seconds> <n> <index file>: a certificate search, then the same search again from scratch with the
/// plans of the first one offered first at every node (all plans counted again, all leaves proven again).
/// Line: index n | lo seconds evals beams plans covers t_beam t_cover t_oracle oracle_ok/oracle | the same for the second run
fn cmd_inject(a: &[String]) {
    use std::io::Write;
    let st = load_states(&a[0]);
    let secs: f64 = a[2].parse().unwrap();
    let n: u32 = a[3].parse().unwrap();
    let idx: Vec<usize> = std::fs::read_to_string(&a[4]).unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
    let done: std::collections::HashSet<usize> = std::fs::read_to_string(&a[1]).unwrap_or_default().lines().map(|l| l.split('\t').next().unwrap().parse().unwrap()).collect();
    let mut out = std::fs::OpenOptions::new().create(true).append(true).open(&a[1]).unwrap();
    let feas = solver::Feas::new();
    let net = std::env::var("ORDER_NET").ok().map(|p| net::Net::load(&p));
    let mut v = solver::Solver::new(256, &feas, net.as_ref());
    v.lt = solver::Lt::new(256);
    for &i in &idx {
        if done.contains(&i) { continue }
        let mut line = format!("{i}\t{n}");
        let mut hints = std::collections::HashMap::new();
        let mut hint_root = None;
        for pass in 0..2 {
            v.tt.clear();
            v.lt.clear();
            let mut g = bag::Bag::new(&mut v);
            bag_env(&mut g);
            if pass == 1 { g.hints = std::mem::take(&mut hints); g.hint_root = hint_root }
            let t = std::time::Instant::now();
            g.deadline = Some(t + std::time::Duration::from_secs_f64(secs));
            let (lo, cert) = g.root(&st[i], n, 3);
            line += &format!("\t|\t{lo:.6}\t{:.2}\t{}\t{}\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{}/{}", t.elapsed().as_secs_f64(), g.st.evals, g.st.beams, g.st.plans, g.st.covers, g.st.t_beam, g.st.t_cover, g.st.t_oracle, g.st.oracle_ok, g.st.oracle);
            if pass == 0 {
                for (k, m) in &g.memo { hints.insert(*k, (m.lazy, m.plans.iter().map(|p| p.0.clone()).collect::<Vec<_>>())); }
                if let Some(c) = &cert {
                    hints.insert((c.b, c.h, c.n as u8), (c.lazy, c.plans.iter().map(|p| p.0.clone()).collect()));
                    hint_root = Some((c.b, c.h, c.n));
                }
            }
        }
        writeln!(out, "{line}").unwrap();
    }
}

/// audit <states> <out.tsv> <threads> <index file>: bounds of P_1..P_4 for the truth audit. Per layer: old solver (2 / 6 / 60 / 30 s),
/// then for an open layer the anytime upper bound + interval search (6 s) and a plan certificate (10 s, n >= 2). P_4 is skipped
/// (interval of P_3 copied down as upper bound) when P_3 is exactly 0. Line: index n lo hi seconds; "index end". Resumes; STOPA stops.
fn cmd_audit(a: &[String]) {
    use std::sync::{atomic::{AtomicUsize, Ordering}, Mutex};
    let st = load_states(&a[0]);
    let threads: usize = a[2].parse().unwrap();
    let idx: Vec<usize> = std::fs::read_to_string(&a[3]).unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
    let done: std::collections::HashSet<usize> = std::fs::read_to_string(&a[1]).unwrap_or_default().lines().filter(|l| l.ends_with("end")).map(|l| l.split('\t').next().unwrap().parse().unwrap()).collect();
    let out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&a[1]).unwrap());
    let feas = solver::Feas::new();
    let net = std::env::var("ORDER_NET").ok().map(|p| net::Net::load(&p));
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let mut v = solver::Solver::new(512, &feas, net.as_ref());
                v.lt = solver::Lt::new(128);
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    if j >= idx.len() || std::path::Path::new("STOPA").exists() { return }
                    let i = idx[j];
                    if done.contains(&i) { continue }
                    v.tt.clear();
                    let mut text = String::new();
                    let mut cap = 1f64;
                    let mut open3 = false;
                    for n in 1..=4u32 {
                        let t = std::time::Instant::now();
                        let (mut lo, mut hi) = (0f64, cap);
                        // P_4 only where P_3 was solved exactly (else it gets the bound of P_3 and nothing more)
                        if cap > 0. && !(n == 4 && open3) {
                            v.deadline = Some(t + std::time::Duration::from_secs_f64([2., 6., 60., 30.][n as usize - 1]));
                            let (l, h) = v.solve(&st[i], n);
                            lo = l;
                            hi = hi.min(h);
                            v.aborted = false;
                            if hi - lo > 1e-5 {
                                v.ubm.clear();
                                v.ub_depth = 0;
                                v.ub_hi = 1.;
                                v.deadline = Some(std::time::Instant::now() + std::time::Duration::from_secs_f64(6.));
                                let (l, h) = v.solve_new(&st[i], n);
                                lo = lo.max(l);
                                hi = hi.min(h);
                                v.aborted = false;
                            }
                            v.deadline = None;
                            if hi - lo > 1e-5 && n >= 2 {
                                v.lt.clear();
                                let mut g = bag::Bag::new(&mut v);
                                g.lazy_nodes = [50_000, 100_000, 0, 0, 0];
                                g.deadline = Some(std::time::Instant::now() + std::time::Duration::from_secs_f64(10.));
                                let (l, _) = g.root(&st[i], n, 3);
                                if l > lo { lo = l.min(hi) }
                            }
                            v.aborted = false;
                            v.deadline = None;
                        } else if cap <= 0. { hi = 0. }
                        if n == 3 { open3 = hi - lo > 1e-5 }
                        cap = cap.min(hi);
                        text += &format!("{i}\t{n}\t{lo:.7}\t{hi:.7}\t{:.2}\n", t.elapsed().as_secs_f64());
                    }
                    text += &format!("{i}\tend\n");
                    out.lock().unwrap().write_all(text.as_bytes()).unwrap();
                }
            });
        }
    });
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some("expand") => cmd_expand(&a[2..]),
        Some("probe") => cmd_probe(&a[2..]),
        Some("solve") => cmd_solve(&a[2..]),
        Some("mc") => cmd_mc(&a[2..]),
        Some("play") => cmd_play(&a[2..]),
        Some("check") => cmd_check(&a[2..]),
        Some("time") => cmd_time(&a[2..]),
        Some("netcheck") => cmd_netcheck(&a[2..]),
        Some("lazy") => cmd_lazy(&a[2..]),
        Some("dfpn") => cmd_dfpn(&a[2..]),
        Some("bagv") => cmd_bagv(&a[2..]),
        Some("bagrun") => cmd_bagrun(&a[2..]),
        Some("freeub") => cmd_freeub(&a[2..]),
        Some("relaxub") => cmd_relaxub(&a[2..]),
        Some("ivl") => cmd_ivl(&a[2..]),
        Some("label") => cmd_label(&a[2..]),
        Some("audit") => cmd_audit(&a[2..]),
        Some("inject") => cmd_inject(&a[2..]),
        Some("labelw") => cmd_labelw(&a[2..]),
        Some("killer") => cmd_killer(&a[2..]),
        Some("wildub") => cmd_wildub(&a[2..]),
        Some("longest") => cmd_longest(&a[2..]),
        Some("mirrorcheck") => cmd_mirrorcheck(&a[2..]),
        Some("tablebuild") => cmd_tablebuild(&a[2..]),
        Some("tableexport") => cmd_tableexport(&a[2..]),
        Some("tablequery") => cmd_tablequery(&a[2..]),
        _ => eprintln!("commands: expand"),
    }
}
