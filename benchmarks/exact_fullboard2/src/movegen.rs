//! CPU move generator, same rules and same bit layout as gpu_movegen/kernel.cu (checked against it by `check_movegen.py`).
//! Board = 10 columns of 20 bits (bit y = row y). Non-T moves that complete a row are dropped, T moves only as T-spins
//! that clear at least one row, pieces with a cell at row >= 20 are dropped.
use crate::tables::*;

pub type Board = [u32; 10];
pub const FULL20: u32 = (1 << 20) - 1;
const B0: i32 = 42;
const FIELD: u64 = ((1u64 << 40) - 1) << 3;
const NX: usize = 16;
const XA: usize = 2;
const XB: usize = 12;

const fn mm(p: usize, r: usize, axis: usize, max: bool) -> i32 {
    let mut m = if max { -9 } else { 9 };
    let mut c = 0;
    while c < 4 {
        let v = if axis == 0 { CELLS[p][r][c].0 } else { CELLS[p][r][c].1 };
        if (max && v > m) || (!max && v < m) {
            m = v;
        }
        c += 1;
    }
    m
}
const fn row_ext(p: usize, r: usize, dy: i32, max: bool) -> i32 {
    let mut m = if max { -9 } else { 9 };
    let mut c = 0;
    while c < 4 {
        let (x, y) = CELLS[p][r][c];
        if y == dy && ((max && x > m) || (!max && x < m)) {
            m = x;
        }
        c += 1;
    }
    m
}

#[inline(always)]
fn ysh(v: u64, dy: i32) -> u64 {
    if dy >= 0 { v >> dy } else { v << -dy }
}
#[inline(always)]
fn fill(s: u64, l: u64) -> u64 {
    s | ((l.wrapping_add(s) ^ l) & l)
}

type Plane = [[u64; NX]; 4];

#[inline(always)]
fn legal<const P: usize, const R: usize>(fre: &[u64; NX], l: &mut Plane) {
    let c = const { CELLS[P][R] };
    for x in XA..=XB {
        // x + dx stays in 0..NX: dx is 0..=3
        let at = |i: usize| unsafe { *fre.get_unchecked(x + c[i].0 as usize) } << c[i].1;
        l[R][x] = at(0) & at(1) & at(2) & at(3);
    }
}

/// Rotation R -> R + D with its kick tests, for all poses at once. Kicks move by at most 2 columns, and legal poses are
/// in columns XA..=XB, so nothing leaves the plane.
#[inline(always)]
fn rotate<const P: usize, const R: usize, const D: usize>(l: &Plane, s: &mut Plane) -> u32 {
    let to = (R + D) & 3;
    let n = const { KN[P][R][D - 1] };
    let (kx, ky) = const { (KX[P][R][D - 1], KY[P][R][D - 1]) };
    let mut fresh = 0u64;
    let mut rem = [0u64; XB - XA + 1];
    rem.copy_from_slice(&s[R][XA..=XB]);
    for a in 0..n {
        let (ox, oy) = (kx[a], ky[a]);
        let mut left = 0u64;
        for i in 0..XB - XA + 1 {
            let nx = ((i + XA) as i32 + ox) as usize;
            unsafe {
                let hit = ysh(rem[i], oy) & l[to].get_unchecked(nx);
                rem[i] &= !ysh(hit, -oy);
                left |= rem[i];
                let t = s[to].get_unchecked_mut(nx);
                fresh |= hit & !*t;
                *t |= hit;
            }
        }
        if left == 0 { break }
    }
    if fresh != 0 { 1 << to } else { 0 }
}

#[inline(always)]
fn spread<const P: usize, const R: usize>(l: &Plane, s: &mut Plane) -> u32 {
    let mut prev = 0u64;
    let mut added = 0u64;
    for x in XA..=XB {
        prev = fill(s[R][x] | (prev & l[R][x]), l[R][x]);
        s[R][x] = prev;
    }
    prev = 0;
    for x in (XA..=XB).rev() {
        let old = s[R][x];
        prev = fill(old | (prev & l[R][x]), l[R][x]);
        added |= prev ^ old;
        s[R][x] = prev;
    }
    let mut dirty = ((added != 0) as u32) << R;
    if P != 3 {
        dirty |= rotate::<P, R, 1>(l, s);
        dirty |= rotate::<P, R, 3>(l, s);
        dirty |= rotate::<P, R, 2>(l, s);
    }
    dirty
}

fn collect(p: usize, r: usize, d: usize, l: &Plane, s: &Plane, rot: &mut Plane) {
    let to = (r + d) & 3;
    for x in XA..=XB {
        let mut rem = s[r][x];
        for a in 0..KN[p][r][d - 1] {
            if rem == 0 {
                break;
            }
            let nx = (x as i32 + KX[p][r][d - 1][a]) as usize;
            let oy = KY[p][r][d - 1][a];
            let hit = ysh(rem, oy) & l[to][nx];
            rem &= !ysh(hit, -oy);
            rot[to][nx] |= hit;
        }
    }
}

fn closure<const P: usize>(fre: &[u64; NX], l: &mut Plane, s: &mut Plane, top: i32) -> bool {
    legal::<P, 0>(fre, l);
    if P != 3 {
        legal::<P, 1>(fre, l);
        legal::<P, 2>(fre, l);
        legal::<P, 3>(fre, l);
    }
    let start = 1u64 << (B0 - 20);
    if l[0][7] & start == 0 {
        return false;
    }
    // Rows >= top are empty, so there every pose with y <= 20 inside the walls is reachable: shifts from the spawn column,
    // turns whose first test always succeeds, shifts again. Starting from all of them gives the same closure faster.
    let states = if P == 3 { 1 } else { 4 };
    for r in 0..states {
        let low = top - const { [mm(P, 0, 1, false), mm(P, 1, 1, false), mm(P, 2, 1, false), mm(P, 3, 1, false)] }[r];
        // y = 20 down to low: bits 22..=42 - low
        let m = ((1u64 << (B0 - low + 1)) - 1) & !((1u64 << (B0 - 20)) - 1);
        for x in XA..=XB { s[r][x] = l[r][x] & m }
    }
    s[0][7] |= start;
    let mut dirty = (1u32 << states) - 1;
    while dirty != 0 {
        if dirty & 1 != 0 { dirty = dirty & !1 | spread::<P, 0>(l, s) }
        if P != 3 {
            if dirty & 2 != 0 { dirty = dirty & !2 | spread::<P, 1>(l, s) }
            if dirty & 4 != 0 { dirty = dirty & !4 | spread::<P, 2>(l, s) }
            if dirty & 8 != 0 { dirty = dirty & !8 | spread::<P, 3>(l, s) }
        }
    }
    true
}

#[inline(always)]
fn free_planes(b: &Board) -> [u64; NX] {
    let mut fre = [0u64; NX];
    for x in 0..10 {
        // bit y -> bit 42 - y
        fre[x + 4] = FIELD & !((b[x] as u64).reverse_bits() >> 21);
    }
    fre
}

/// Remove the rows in `m` from every column.
#[inline(always)]
pub fn clear_rows(b: &Board, m: u32) -> Board {
    let mut o = [0u32; 10];
    for x in 0..10 {
        o[x] = unsafe { std::arch::x86_64::_pext_u32(b[x], !m) };
    }
    o
}

/// Calls f(child board) for every distinct non-T placement (p != 5) or T-spin (p == 5) of a board without full rows.
pub fn expand(b: &Board, p: usize, out: &mut Vec<Board>) {
    let fre = free_planes(b);
    let mut l: Plane = [[0; NX]; 4];
    let mut s: Plane = [[0; NX]; 4];
    let top = 32 - b.iter().fold(0, |a, c| a | c).leading_zeros() as i32;
    let ok = match p {
        0 => closure::<0>(&fre, &mut l, &mut s, top),
        1 => closure::<1>(&fre, &mut l, &mut s, top),
        2 => closure::<2>(&fre, &mut l, &mut s, top),
        3 => closure::<3>(&fre, &mut l, &mut s, top),
        4 => closure::<4>(&fre, &mut l, &mut s, top),
        5 => closure::<5>(&fre, &mut l, &mut s, top),
        _ => closure::<6>(&fre, &mut l, &mut s, top),
    };
    if !ok {
        return;
    }
    if p == 5 {
        return expand_t(b, &fre, &l, &s, out);
    }
    match p {
        0 => emit::<0>(b, &fre, &l, &s, out),
        1 => emit::<1>(b, &fre, &l, &s, out),
        2 => emit::<2>(b, &fre, &l, &s, out),
        3 => emit::<3>(b, &fre, &l, &s, out),
        4 => emit::<4>(b, &fre, &l, &s, out),
        _ => emit::<6>(b, &fre, &l, &s, out),
    }
}

/// Non-T placements: resting poses inside the 20 rows that complete no row; equal cell sets once.
fn emit<const P: usize>(b: &Board, fre: &[u64; NX], l: &Plane, s: &Plane, out: &mut Vec<Board>) {
    // rows complete without the columns lo..hi: pre[lo] & suf[hi + 1] (flipped bits)
    let (mut pre, mut suf) = ([FIELD; 11], [FIELD; 11]);
    for c in 0..10 { pre[c + 1] = pre[c] & !fre[c + 4] }
    for c in (0..10).rev() { suf[c] = suf[c + 1] & !fre[c + 4] }
    if pre[10] != 0 { return }
    let states = if P == 3 { 1 } else { 4 };
    let orient = if P == 3 { 1 } else if P == 0 || P == 4 || P == 6 { 2 } else { 4 };
    const fn ext(p: usize) -> [[i32; 4]; 4] {
        let mut e = [[0; 4]; 4];
        let mut r = 0;
        while r < 4 {
            e[r] = [mm(p, r, 0, false), mm(p, r, 0, true), mm(p, r, 1, false), mm(p, r, 1, true)];
            r += 1;
        }
        e
    }
    let e = const { ext(P) };
    let mut lock = [[0u64; 10]; 4];
    for r in 0..states {
        let o = r % orient;
        let [lo, hi, ylo, _] = e[r];
        for c in 0..(10 + lo - hi) as usize {
            let x = (c as i32 - lo + 4) as usize;
            lock[o][c] |= ysh(s[r][x] & !(l[r][x] >> 1), ylo - e[o][2]);
        }
    }
    for r in 0..orient {
        let [lo, hi, ylo, yhi] = e[r];
        let cells = const { CELLS[P] }[r];
        let span = const {
            let mut t = [[(0i32, 0i32); 4]; 4];
            let mut r = 0;
            while r < 4 {
                let mut dy = 0;
                while dy < 4 {
                    t[r][dy] = (row_ext(P, r, dy as i32, false), row_ext(P, r, dy as i32, true));
                    dy += 1;
                }
                r += 1;
            }
            t
        }[r];
        for c in 0..(10 + lo - hi) as usize {
            let mut m = lock[r][c] & (!0u64 << (B0 - 19 + yhi));
            if m == 0 { continue }
            for dy in ylo..=yhi {
                let (a, z) = span[dy as usize];
                m &= !((pre[(c as i32 + a - lo) as usize] & suf[(c as i32 + z - lo + 1) as usize]) << dy);
            }
            while m != 0 {
                let y = B0 - m.trailing_zeros() as i32;
                m &= m - 1;
                let mut o = *b;
                for (dx, dy) in cells { o[(c as i32 - lo + dx) as usize] |= 1 << (y + dy) }
                out.push(o);
            }
        }
    }
}

fn expand_t(b: &Board, fre: &[u64; NX], l: &Plane, s: &Plane, out: &mut Vec<Board>) {
    let from = out.len();
    let mut rot: Plane = [[0; NX]; 4];
    for r in 0..4 {
        for d in 1..4 {
            collect(5, r, d, l, s, &mut rot);
        }
    }
    let (mut pre, mut suf) = ([FULL20; 11], [FULL20; 11]);
    for c in 0..10 {
        pre[c + 1] = pre[c] & b[c];
    }
    for c in (0..10).rev() {
        suf[c] = suf[c + 1] & b[c];
    }
    for r in 0..4 {
        let (lo, hi, ylo, yhi) = (mm(5, r, 0, false), mm(5, r, 0, true), mm(5, r, 1, false), mm(5, r, 1, true));
        let mut c = 0;
        while c + hi - lo < 10 {
            let x = (c - lo + 4) as usize;
            let mut m = rot[r][x] & !(l[r][x] >> 1) & (!0u64 << (B0 - 19 + yhi));
            if m != 0 {
                let (oc, oc2) = (!fre[x], !fre[x + 2]);
                let (bl, br) = (oc, oc2);
                let (tl, tr) = ((oc << 2) | 3, (oc2 << 2) | 3);
                let three = (bl & br & (tl | tr)) | (tl & tr & (bl | br));
                let still = !l[r][x - 1] & !l[r][x + 1] & !(l[r][x] << 1);
                m &= three | still;
            }
            while m != 0 {
                let y = B0 - m.trailing_zeros() as i32;
                m &= m - 1;
                let mut full = pre[10];             // rows that were full before (never in solver positions)
                for dy in ylo..=yhi {
                    let a = (c + row_ext(5, r, dy, false) - lo) as usize;
                    let e = (c + row_ext(5, r, dy, true) - lo + 1) as usize;
                    full |= ((pre[a] & suf[e]) >> (y + dy) & 1) << (y + dy);
                }
                if full == 0 {
                    continue;
                }
                let mut o = *b;
                for (dx, dy) in CELLS[5][r] {
                    o[(c - lo + dx) as usize] |= 1 << (y + dy);
                }
                let o = clear_rows(&o, full);
                if !out[from..].contains(&o) {
                    out.push(o);
                }
            }
            c += 1;
        }
    }
}

fn expand_t_info_in(b: &Board, fre: &[u64; NX], l: &Plane, s: &Plane, out: &mut Vec<(Board, Board, u32)>) {
    let from = out.len();
    let mut rot: Plane = [[0; NX]; 4];
    for r in 0..4 {
        for d in 1..4 {
            collect(5, r, d, l, s, &mut rot);
        }
    }
    let (mut pre, mut suf) = ([FULL20; 11], [FULL20; 11]);
    for c in 0..10 {
        pre[c + 1] = pre[c] & b[c];
    }
    for c in (0..10).rev() {
        suf[c] = suf[c + 1] & b[c];
    }
    for r in 0..4 {
        let (lo, hi, ylo, yhi) = (mm(5, r, 0, false), mm(5, r, 0, true), mm(5, r, 1, false), mm(5, r, 1, true));
        let mut c = 0;
        while c + hi - lo < 10 {
            let x = (c - lo + 4) as usize;
            let mut m = rot[r][x] & !(l[r][x] >> 1) & (!0u64 << (B0 - 19 + yhi));
            if m != 0 {
                let (oc, oc2) = (!fre[x], !fre[x + 2]);
                let (bl, br) = (oc, oc2);
                let (tl, tr) = ((oc << 2) | 3, (oc2 << 2) | 3);
                let three = (bl & br & (tl | tr)) | (tl & tr & (bl | br));
                let still = !l[r][x - 1] & !l[r][x + 1] & !(l[r][x] << 1);
                m &= three | still;
            }
            while m != 0 {
                let y = B0 - m.trailing_zeros() as i32;
                m &= m - 1;
                let mut full = pre[10];             // rows that were full before (never in solver positions)
                for dy in ylo..=yhi {
                    let a = (c + row_ext(5, r, dy, false) - lo) as usize;
                    let e = (c + row_ext(5, r, dy, true) - lo + 1) as usize;
                    full |= ((pre[a] & suf[e]) >> (y + dy) & 1) << (y + dy);
                }
                if full == 0 {
                    continue;
                }
                let mut o = *b;
                let mut t = [0u32; 10];
                for (dx, dy) in CELLS[5][r] {
                    o[(c - lo + dx) as usize] |= 1 << (y + dy);
                    t[(c - lo + dx) as usize] |= 1 << (y + dy);
                }
                let o = clear_rows(&o, full);
                if !out[from..].iter().any(|x| x.0 == o) {
                    out.push((o, t, full));
                }
            }
            c += 1;
        }
    }
}

/// T-spins of a board as (child board, cells of the T before the clear, rows cleared).
pub fn expand_t_info(b: &Board) -> Vec<(Board, Board, u32)> {
    let fre = free_planes(b);
    let mut l: Plane = [[0; NX]; 4];
    let mut s: Plane = [[0; NX]; 4];
    let top = 32 - b.iter().fold(0, |a, c| a | c).leading_zeros() as i32;
    let mut out = Vec::new();
    if closure::<5>(&fre, &mut l, &mut s, top) { expand_t_info_in(b, &fre, &l, &s, &mut out) }
    out
}

pub fn from_rows(rows: &[u16]) -> Board {
    let mut b = [0u32; 10];
    for (y, r) in rows.iter().enumerate().take(20) {
        for x in 0..10 {
            b[x] |= ((*r as u32 >> x) & 1) << y;
        }
    }
    b
}
pub fn to_rows(b: &Board) -> [u16; 20] {
    let mut r = [0u16; 20];
    for y in 0..20 {
        for x in 0..10 {
            r[y] |= ((b[x] >> y & 1) as u16) << x;
        }
    }
    r
}
