//! Rows at the bottom that can not matter before the n-th T-spin. The argument is written down in docs/DEAD_ROWS_20261223.md.
//!
//! base(M) = start board without the rows in M and without any placed piece. Every board of the game after the clears M contains it.
//!   1. Poses: whatever a piece can reach on a fuller board it can reach on base(M) when a turn may use any legal kick test.
//!   2. Rows: a T-spin clears rows inside a window of three neighbouring rows, and a row is complete only if each of its empty
//!      cells was reachable at some moment before.
//! `lowest(b, n)` searches all M that n - 1 T-spins can produce under 1 and 2 and returns the lowest row R that a piece can touch.
//! The game reads nothing below row R - 1 (support and T corners are one row below the piece), so the first R - 1 rows can go.
use crate::movegen::{Board, FULL20};
use crate::tables::*;
use std::collections::HashMap;

const OY: i32 = 4; // bit y + OY = row y of a pose origin or a cell
const NX: usize = 18; // column x + 4

fn sh(v: u64, d: i32) -> u64 { if d >= 0 { v << d } else { v >> -d } }

/// Cells (10 columns of rows) that some piece can cover on this board, any legal kick test allowed.
pub fn touched(b: &Board) -> [u32; 10] {
    let mut free = [0u64; NX];
    for x in 0..10 { free[x + 4] = (!(b[x] as u64) & ((1 << 28) - 1)) << OY } // rows 0..27, nothing above row 19 is filled
    let mut out = [0u64; NX];
    for p in 0..7 {
        let states = if p == 3 { 1 } else { 4 };
        let mut l = [[0u64; NX]; 4];
        let mut s = [[0u64; NX]; 4];
        for r in 0..states {
            for x in 2..13 {
                let mut m = !0u64;
                for (dx, dy) in CELLS[p][r] { m &= free[x + dx as usize] >> dy }
                l[r][x] = m;
                s[r][x] = m & (0b111 << (20 + OY)); // every pose with its origin in rows 20..22: free sky
            }
        }
        loop {
            let old = s;
            for r in 0..states {
                for x in 2..13 {
                    let mut v = s[r][x] | (s[r][x - 1] | s[r][x + 1]) & l[r][x];
                    loop { let w = v | v >> 1 & l[r][x]; if w == v { break } v = w }
                    s[r][x] = v;
                }
                if p == 3 { continue }
                for d in 1..4 {
                    let to = (r + d) & 3;
                    for i in 0..KN[p][r][d - 1] {
                        let (kx, ky) = (KX[p][r][d - 1][i], KY[p][r][d - 1][i]);
                        for x in 2..13i32 {
                            let nx = x + kx;
                            if (2..13).contains(&nx) { s[to][nx as usize] |= sh(s[r][x as usize], ky) & l[to][nx as usize] }
                        }
                    }
                }
            }
            if s == old { break }
        }
        for r in 0..states {
            for x in 2..13 { for (dx, dy) in CELLS[p][r] { out[x + dx as usize] |= s[r][x] << dy } }
        }
    }
    std::array::from_fn(|x| (out[x + 4] >> OY) as u32 & FULL20)
}

fn height(b: &Board) -> i32 { 32 - b.iter().fold(0, |a, c| a | c).leading_zeros() as i32 }

pub struct Lowest {
    /// lowest[n - 1] = lowest row a piece can touch before the n-th T-spin is done (including its T).
    pub row: [i32; 5],
    /// Boards looked at (sets of cleared rows).
    pub sets: usize,
}

/// `limit`: most sets of cleared rows to look at; when it is reached the remaining layers get row 0 (nothing is cropped).
pub fn lowest(b: &Board, nmax: usize, limit: usize) -> Lowest {
    let top = height(b);
    let mut res = Lowest { row: [0; 5], sets: 0 };
    // set of cleared original rows -> cells of the original board that were reachable on some way to it
    let mut now: HashMap<u32, [u32; 10]> = HashMap::from([(0, [0; 10])]);
    let mut low = 20;
    for n in 0..nmax {
        let mut next: HashMap<u32, [u32; 10]> = HashMap::new();
        for (&gone, seen) in &now {
            res.sets += 1;
            if res.sets > limit { return res }
            // board without the cleared rows; rows[i] = original row now at height i
            let rows: Vec<u32> = (0..20u32).filter(|y| gone >> y & 1 == 0).collect();
            let mut c = [0u32; 10];
            for x in 0..10 { for (i, y) in rows.iter().enumerate() { c[x] |= (b[x] >> y & 1) << i } }
            let t = touched(&c);
            let mut cells = *seen;
            for x in 0..10 { for (i, y) in rows.iter().enumerate() { cells[x] |= (t[x] >> i & 1) << y } }
            for x in 0..10 { if cells[x] != 0 { low = low.min(cells[x].trailing_zeros() as i32) } }
            if n + 1 == nmax { continue }
            // rows of the start board that can be complete now; rows above it are new and leave nothing behind
            let can: Vec<bool> = rows.iter().map(|&y| (y as i32) < top && (0..10).all(|x| (b[x] | cells[x]) >> y & 1 != 0)).collect();
            let mut add = |m: u32| {
                let e = next.entry(gone | m).or_insert([0; 10]);
                for x in 0..10 { e[x] |= cells[x] }
            };
            add(0); // a T-spin in new rows only
            for i in 0..rows.len() {
                for set in 1..8u32 {
                    if set & 1 == 0 { continue } // windows that start with a cleared row: every subset once
                    let mut m = 0;
                    let ok = (0..3).all(|k| set >> k & 1 == 0 || i + k < rows.len() && can[i + k] && { m |= 1 << rows[i + k]; true });
                    if ok { add(m) }
                }
            }
        }
        res.row[n] = low;
        if low <= 1 { // nothing to remove any more: the row can only go down
            for r in &mut res.row[n..] { *r = low }
            return res;
        }
        now = next;
    }
    res
}

/// Rows to remove for n T-spins still to do.
pub fn crop_rows(low: i32) -> i32 { (low - 1).max(0) }
