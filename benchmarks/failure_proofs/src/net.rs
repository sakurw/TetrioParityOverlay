//! Small row-pattern network (train_order.py) used only to order moves; it never changes a value.
use crate::movegen::*;

const D: usize = 32;
const M: usize = 16; // second layer
pub type V = [f32; D];

pub struct Net {
    pat: Vec<V>, // 8 x 512
    row: Vec<V>, // 20 x 1024
    ctx: Vec<V>, // 8 hold, 128 bag, 5 x 8 queue
    bias: V,
    l1: Vec<[f32; M]>, // [input][output] so that the product is a sum of scaled rows
    b1: [f32; M],
    l2: Vec<[f32; M]>, // 5 x M
    b2: [f32; 5],
}

#[inline(always)]
fn add(a: &mut V, b: &V) {
    for i in 0..D { a[i] += b[i] }
}

impl Net {
    pub fn load(path: &str) -> Net {
        let raw = std::fs::read(path).unwrap();
        let f: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut at = 0;
        let mut take = |n: usize| -> Vec<V> {
            let r = f[at..at + n * D].chunks_exact(D).map(|c| c.try_into().unwrap()).collect();
            at += n * D;
            r
        };
        let (pat, row, ctx) = (take(8 * 512), take(20 * 1024), take(176));
        let bias = take(1)[0];
        let w1 = take(M); // [out][in]
        let mut l1 = vec![[0f32; M]; D];
        for i in 0..M { for j in 0..D { l1[j][i] = w1[i][j] } }
        let b1 = f[at..at + M].try_into().unwrap();
        at += M;
        let l2 = f[at..at + 5 * M].chunks_exact(M).map(|c| c.try_into().unwrap()).collect();
        at += 5 * M;
        assert!(f.len() == at + 5);
        Net { pat, row, ctx, bias, l1, b1, l2, b2: f[at..].try_into().unwrap() }
    }

    /// Board part of the first layer.
    pub fn board(&self, b: &Board) -> V {
        let mut a = self.bias;
        let all = b.iter().fold(0, |x, y| x | y);
        let top = 32 - all.leading_zeros() as usize; // rows used
        let mut c = [0u32; 10];
        for x in 0..10 { c[x] = b[x] << 1 | 1 } // floor row first
        for y in 0..(top + 1).min(21) {
            for x in 0..8 {
                let p = (c[x] >> y & 7) | (c[x + 1] >> y & 7) << 3 | (c[x + 2] >> y & 7) << 6;
                if p != 0 { add(&mut a, &self.pat[x * 512 + p as usize]) }
            }
        }
        for y in 0..top {
            let mut r = 0;
            for x in 0..10 { r |= (b[x] >> y & 1) << x }
            if r != 0 { add(&mut a, &self.row[y * 1024 + r as usize]) }
        }
        a
    }
    /// Same as board(new), from the sum of a board that differs in a few cells.
    pub fn board_from(&self, old: &Board, base: &V, new: &Board) -> V {
        let mut a = *base;
        let (mut c, mut d) = ([0u32; 10], [0u32; 10]);
        let mut rows = 0;
        for x in 0..10 {
            c[x] = old[x] << 1 | 1;
            d[x] = new[x] << 1 | 1;
            rows |= old[x] ^ new[x];
        }
        for x in 0..8 {
            let z = (c[x] ^ d[x]) | (c[x + 1] ^ d[x + 1]) | (c[x + 2] ^ d[x + 2]);
            let mut m = z | z >> 1 | z >> 2;
            while m != 0 {
                let y = m.trailing_zeros();
                m &= m - 1;
                let p = |c: &Board| ((c[x] >> y & 7) | (c[x + 1] >> y & 7) << 3 | (c[x + 2] >> y & 7) << 6) as usize;
                let (o, n) = (&self.pat[x * 512 + p(&c)], &self.pat[x * 512 + p(&d)]);
                for i in 0..D { a[i] += n[i] - o[i] }
            }
        }
        while rows != 0 {
            let y = rows.trailing_zeros() as usize;
            rows &= rows - 1;
            let r = |b: &Board| (0..10).fold(0, |r, x| r | (b[x] >> y & 1) << x) as usize;
            let (o, n) = (&self.row[y * 1024 + r(old)], &self.row[y * 1024 + r(new)]);
            for i in 0..D { a[i] += n[i] - o[i] }
        }
        a
    }
    /// Hold, visible pieces after the move, bag set after them (only used when 5 pieces are visible).
    pub fn context(&self, h: u8, w: &[u8], bag: u8) -> V {
        let mut a = self.ctx[(h & 7) as usize];
        add(&mut a, &self.ctx[8 + if w.len() >= 5 { bag as usize } else { 0 }]);
        for i in 0..5 { add(&mut a, &self.ctx[136 + i * 8 + if i < w.len() { w[i] as usize } else { 7 }]) }
        a
    }
    fn hidden(&self, board: &V, ctx: &V) -> [f32; M] {
        let mut m = self.b1;
        for j in 0..D {
            let s = (board[j] + ctx[j]).max(0.);
            if s > 0. { for i in 0..M { m[i] += s * self.l1[j][i] } }
        }
        m
    }
    #[inline(always)]
    fn out(&self, m: &[f32; M], k: usize) -> f32 {
        let mut t = [0f32; 8];
        for i in 0..M { t[i & 7] += m[i].max(0.) * self.l2[k][i] }
        self.b2[k] + t.iter().sum::<f32>()
    }
    /// Logit of layer n (n >= 1).
    pub fn finish(&self, board: &V, ctx: &V, n: u32) -> f32 {
        self.out(&self.hidden(board, ctx), n as usize - 1)
    }
    pub fn logits(&self, b: &Board, h: u8, w: &[u8], bag: u8) -> [f32; 5] {
        let m = self.hidden(&self.board(b), &self.context(h, w, bag));
        std::array::from_fn(|k| self.out(&m, k))
    }
}
