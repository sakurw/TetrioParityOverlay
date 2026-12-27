//! Versus elements: attack of a lock under the main rules (combo factor, surge, all clear), own
//! combo and chain along a line, and the own queue of incoming garbage (columns are guesses).
//! Nothing here runs while all of its weights have their defaults.

use crate::bot::freestyle::Weights;
use crate::data::*;

/// Part of the position (and of the transposition key). All zero while nothing needs it, so that
/// the default search merges the same positions as before.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VersusState {
    /// clears in a row up to now
    pub combo: u8,
    /// hard clears since the last break
    pub chain: u8,
    /// rows still queued (always the tail of `VersusRules::queue`)
    pub left: u8,
    /// locks since the root; counted only for a queue or the margin time
    pub lock: u8,
}

impl VersusState {
    #[inline]
    pub fn key(&self) -> u32 {
        u32::from_le_bytes([self.combo, self.chain, self.left, self.lock])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueuedAttack {
    pub rows: u8,
    /// locks of the line that must pass before it may enter (0 = after the first one)
    pub wait: u8,
    /// guessed hole column
    pub hole: u8,
}

/// The attack rules of the game; default = RULE=1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GameRules {
    pub all_clear: u32,
    pub surge: bool,
    /// B2B bonus that grows with the chain instead of the flat 1
    pub chain_bonus: bool,
    /// turn of the first lock of a line, and turn at which the margin time starts (MAX = never)
    pub turn: u32,
    pub margin_from: u32,
}

/// Margin time: factor on every attack of a turn.
pub fn margin_time(turn: u32, from: u32) -> f64 {
    1.0 + 0.00296 * turn.saturating_sub(from) as f64
}

impl Default for GameRules {
    fn default() -> Self {
        GameRules { all_clear: 5, surge: true, chain_bonus: false, turn: 0, margin_from: u32::MAX }
    }
}

/// What a search knows besides the position; fixed for one tree.
#[derive(Clone, Debug)]
pub struct VersusRules {
    /// combo and chain are followed along the line
    pub track: bool,
    /// some new reward is not 0
    pub rewards: bool,
    /// some new part of the evaluation is not 0
    pub statics: bool,
    pub discount: f32,
    pub exact_backup: bool,
    /// garbage rows are followed along the line
    pub marks: bool,
    pub game: GameRules,
    /// the chain matters (else it stays 0 while combo and queue are followed)
    pub chain: bool,
    pub queue: Vec<QueuedAttack>,
}

/// How values go up the tree.
#[derive(Clone, Copy, Debug)]
pub struct BackUp {
    pub discount: f32,
    pub exact: bool,
}

/// Raw parts of the new rewards of one lock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LockParts {
    pub base_attack: u32,
    /// attack of play_versus, surge and all clear included
    pub rule_attack: u32,
    pub surge: u32,
    pub all_clear: bool,
    /// rows sent for the all clear
    pub all_clear_rows: u32,
    pub cancelled: u32,
    /// the same rows by the size of the attack they were taken from: 1-2, 3-6, 7+ rows
    pub cancelled_of: [u32; 3],
    pub entered: u32,
}

/// Raw parts of the new terms of the evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StaticParts {
    pub high: u32,
    pub holes: u32,
    pub dig_depth: u32,
}

/// B2B bonus of a hard clear that is the k-th continuation of its chain (0 for the first clear after a
/// break). Season 1 formula of SPEC3.md, not confirmed yet: change it here only.
pub fn chain_bonus(k: u32) -> f64 {
    if k == 0 {
        return 0.0;
    }
    let l = (1.0 + 0.8 * k as f64).ln();
    (1.0 + l).floor() + if k == 1 { 0.0 } else { (1.0 + l.fract()) / 3.0 }
}

/// (base attack, attack with combo factor but without surge and all clear)
pub fn lock_attack(spin: Spin, lines: u32, b2b_clear: bool, combo: u32, b2b_bonus: f64, margin: f64) -> (u32, u32) {
    if lines == 0 {
        return (0, 0);
    }
    let base = b2b_clear as u32
        + match (spin, lines) {
            (Spin::Full, n) => 2 * n,
            (Spin::Mini, n) => n - 1,
            (Spin::None, 4) => 4,
            (Spin::None, n) => n - 1,
        };
    let full = (base - b2b_clear as u32) as f64 + b2b_bonus;
    let with_combo = if full > 0.0 {
        (full * (1.0 + 0.25 * combo as f64) * margin) as u32
    } else if combo > 1 {
        ((1.0 + 1.25 * combo as f64).ln() * margin) as u32
    } else {
        0
    };
    (base, with_combo)
}

#[inline]
pub fn tallest(board: &Board) -> u32 {
    64 - board.cols.iter().fold(0, |a, b| a | b).leading_zeros()
}

/// H: rows of the tallest column above 10.
#[inline]
pub fn high_rows(board: &Board) -> u32 {
    tallest(board).saturating_sub(10)
}

/// Filled cells above the uppermost row whose only empty cell is covered, at most 20.
pub fn dig_depth(board: &Board) -> u32 {
    let (mut one, mut two, mut covered) = (0u64, 0u64, 0u64);
    for &c in &board.cols {
        two |= one & !c;
        one |= !c;
        let h = 64 - c.leading_zeros();
        covered |= !c & if h == 64 { !0 } else { (1 << h) - 1 };
    }
    let rows = one & !two & covered;
    if rows == 0 {
        return 0;
    }
    let y = 63 - rows.leading_zeros();
    // a covered cell has a filled one above it, so y < 63
    let cells: u32 = board.cols.iter().map(|&c| (c >> (y + 1)).count_ones()).sum();
    cells.min(20)
}

/// play_versus: a board with a cell in row 34 or higher is lost at the next turn
pub fn within_limits(board: &Board) -> bool {
    tallest(board) <= 34
}

impl VersusRules {
    /// `queue`: own queue, front first; dropped when the weights do not use it.
    pub fn new(w: &Weights, queue: &[QueuedAttack], game: GameRules) -> Self {
        let mut room = 255u32;
        let queue: Vec<_> = if w.uses_queue() {
            queue
                .iter()
                .map(|a| {
                    let rows = (a.rows as u32).min(room);
                    room -= rows;
                    QueuedAttack { rows: rows as u8, ..*a }
                })
                .filter(|a| a.rows > 0)
                .collect()
        } else {
            vec![]
        };
        let state = w.attack_extra != 0.0
            || w.surge != 0.0
            || w.spike != 0.0
            || w.chain_len != 0.0
            || w.combo_len != 0.0;
        VersusRules {
            track: state || !queue.is_empty(),
            rewards: w.attack_extra != 0.0
                || w.surge != 0.0
                || w.spike != 0.0
                || w.clear_high != 0.0
                || w.cancel != 0.0
                || w.has_cancel_sizes(),
            statics: w.chain_len != 0.0
                || w.combo_len != 0.0
                || w.high != 0.0
                || w.high2 != 0.0
                || w.holes_high != 0.0
                || w.dig_depth != 0.0
                || w.pending != 0.0
                || w.pending_high != 0.0
                || w.has_runs()
                || w.has_garuns()
                || w.has_top()
                || w.pend_count != 0.0
                || w.has_pend(),
            discount: w.discount,
            exact_backup: w.exact_backup,
            marks: w.has_garuns() || w.has_top(),
            game,
            chain: game.surge || game.chain_bonus || w.chain_len != 0.0,
            queue,
        }
    }

    pub fn back_up(&self) -> BackUp {
        BackUp { discount: self.discount, exact: self.exact_backup }
    }

    /// State of the root; zero when nothing needs it.
    pub fn root_state(&self, combo: u32, chain: u32) -> VersusState {
        if !self.track {
            return VersusState::default();
        }
        VersusState {
            combo: combo.min(255) as u8,
            chain: if self.chain { chain.min(255) as u8 } else { 0 },
            left: self.queue.iter().map(|a| a.rows).sum(),
            lock: 0,
        }
    }

    #[inline]
    pub fn has_queue(&self) -> bool {
        !self.queue.is_empty()
    }

    /// Second half of a lock, after `GameState::advance`: attack, combo and chain, cancelling, entry.
    pub fn after_lock(&self, state: &mut GameState, info: &PlacementInfo) -> LockParts {
        let mut p = LockParts::default();
        if !self.track {
            return p;
        }
        let vs = &mut state.vs;
        let lines = info.lines_cleared;
        if lines > 0 {
            let hard = lines == 4 || !matches!(info.placement.spin, Spin::None);
            let bonus = match vs.chain {
                _ if !info.back_to_back => 0.0,
                k if self.game.chain_bonus => chain_bonus(k as u32),
                _ => 1.0,
            };
            let margin = margin_time(self.game.turn + vs.lock as u32, self.game.margin_from);
            let (base, with_combo) =
                lock_attack(info.placement.spin, lines, info.back_to_back, vs.combo as u32, bonus, margin);
            if self.game.surge && !hard && vs.chain > 4 {
                p.surge = vs.chain as u32 - 1;
            }
            p.all_clear = info.perfect_clear;
            p.base_attack = base;
            p.all_clear_rows = if p.all_clear { (self.game.all_clear as f64 * margin) as u32 } else { 0 };
            p.rule_attack = with_combo + p.surge + p.all_clear_rows;
            vs.combo = vs.combo.saturating_add(1);
            vs.chain = if hard && self.chain { vs.chain.saturating_add(1) } else { 0 };
            p.cancelled = p.rule_attack.min(vs.left as u32);
            if p.cancelled > 0 {
                let mut hit = p.cancelled;
                for (_, m) in waiting(&self.queue, vs.left) {
                    let x = m.min(hit);
                    p.cancelled_of[(m >= 3) as usize + (m >= 7) as usize] += x;
                    hit -= x;
                    if hit == 0 {
                        break;
                    }
                }
                vs.left -= p.cancelled as u8;
            }
        } else {
            vs.combo = 0;
            if vs.left > 0 {
                p.entered = self.enter(&mut state.board, vs);
                if self.marks {
                    state.marks = state.marks << p.entered | ((1 << p.entered) - 1);
                }
            }
        }
        if self.has_queue() || self.game.margin_from != u32::MAX {
            vs.lock = vs.lock.saturating_add(1);
        }
        p
    }

    fn enter(&self, board: &mut Board, vs: &mut VersusState) -> u32 {
        // rows of the whole queue that are gone already
        let mut gone = self.queue.iter().map(|a| a.rows as u32).sum::<u32>() - vs.left as u32;
        let mut room = 8;
        for a in &self.queue {
            let rows = a.rows as u32;
            if gone >= rows {
                gone -= rows;
                continue;
            }
            if room == 0 || a.wait > vs.lock {
                break;
            }
            let n = (rows - gone).min(room);
            gone = 0;
            room -= n;
            let full = (1u64 << n) - 1;
            for (x, c) in board.cols.iter_mut().enumerate() {
                *c = *c << n | if x == a.hole as usize { 0 } else { full };
            }
        }
        vs.left -= (8 - room) as u8;
        8 - room
    }

    /// `tall_before`: tallest column before the lock.
    pub fn reward(&self, w: &Weights, p: &LockParts, lines: u32, tall_before: u32) -> f32 {
        if lines == 0 {
            return 0.0;
        }
        let high_before = tall_before.saturating_sub(10);
        let by_size = if p.cancelled > 0 && tall_before < 10 && w.has_cancel_sizes() {
            let [s, m, l] = p.cancelled_of;
            (w.cancel_s * s as f32 + w.cancel_m * m as f32 + w.cancel_l * l as f32)
                * (1.0 - tall_before as f32 / 10.0)
        } else {
            0.0
        };
        let combo_part =
            p.rule_attack as f32 - p.base_attack as f32 - p.surge as f32 - p.all_clear_rows as f32;
        w.attack_extra * combo_part
            + w.surge * p.surge as f32
            + w.spike * p.rule_attack.saturating_sub(4) as f32
            + w.clear_high * (lines * high_before) as f32
            + w.cancel * p.cancelled as f32
            + by_size
    }
}

pub fn static_parts(board: &Board) -> StaticParts {
    StaticParts {
        high: high_rows(board),
        holes: crate::bot::freestyle::hole_count(board),
        dig_depth: dig_depth(board),
    }
}

/// Part C: rows in runs of 1-2, 3-7, 8+ rows whose only empty cell is in the same column, then the
/// same for runs with nothing above that cell.
/// `among`: only these rows (all, or the garbage rows).
pub fn run_rows(board: &Board, among: u64) -> [u32; 6] {
    let (mut one, mut two) = (0u64, 0u64);
    for &c in &board.cols {
        two |= one & !c;
        one |= !c;
    }
    let rows = one & !two & among;
    let mut out = [0; 6];
    if rows == 0 {
        return out;
    }
    for &c in &board.cols {
        let mut left = rows & !c;
        while left != 0 {
            let y = left.trailing_zeros();
            let n = (left >> y).trailing_ones();
            left &= !(((1u64 << n) - 1) << y);
            let class = (n >= 3) as usize + (n >= 8) as usize;
            out[class] += n;
            if c >> (y + n) == 0 {
                out[class + 3] += n;
            }
        }
    }
    out
}

/// Waiting attacks, front first: index in the queue, rows left.
fn waiting(queue: &[QueuedAttack], left: u8) -> impl Iterator<Item = (usize, u32)> + '_ {
    let mut gone = queue.iter().map(|a| a.rows as u32).sum::<u32>() - left as u32;
    queue.iter().enumerate().filter_map(move |(i, a)| {
        let used = gone.min(a.rows as u32);
        gone -= used;
        (used < a.rows as u32).then(|| (i, a.rows as u32 - used))
    })
}

/// Part D: the garbage runs of a board.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TopRun {
    pub runs: u32,
    /// rows of the uppermost run
    pub rows: u32,
    /// filled cells above it in its hole column
    pub above: u32,
    /// its hole column is the lowest one (or as low) without the garbage rows
    pub lowest: bool,
}

pub fn top_run(board: &Board, marks: u64) -> TopRun {
    let (mut one, mut two) = (0u64, 0u64);
    for &c in &board.cols {
        two |= one & !c;
        one |= !c;
    }
    let rows = one & !two & marks;
    let mut out = TopRun::default();
    if rows == 0 {
        return out;
    }
    let top = 63 - rows.leading_zeros();
    let mut hole = 0;
    for (x, &c) in board.cols.iter().enumerate() {
        let mine = rows & !c;
        out.runs += (mine & !(mine << 1)).count_ones();
        if mine >> top & 1 != 0 {
            hole = x;
            out.rows = (mine << (63 - top)).leading_ones();
            out.above = (c >> top).count_ones();
        }
    }
    // rows are taken out from below, so the order of the heights is that of the highest own cells
    let own = |x: usize| 64 - (board.cols[x] & !marks).leading_zeros();
    let mine = own(hole);
    out.lowest = (0..10).all(|x| own(x) >= mine);
    out
}

/// Part C: rows of waiting attacks with 1-2, 3-7, 8+ rows left.
pub fn waiting_rows(queue: &[QueuedAttack], left: u8) -> [u32; 3] {
    let (mut left, mut out) = (left as u32, [0; 3]);
    for a in queue.iter().rev() {
        let m = left.min(a.rows as u32);
        if m == 0 {
            break;
        }
        out[(m >= 3) as usize + (m >= 8) as usize] += m;
        left -= m;
    }
    out
}

/// New terms of the evaluation of a final position.
pub fn static_value(w: &Weights, board: &Board, vs: &VersusState, queue: &[QueuedAttack], marks: u64) -> f32 {
    let mut v = w.chain_len * vs.chain.min(8) as f32
        + w.combo_len * vs.combo.min(8) as f32
        + w.pending * vs.left as f32;
    let h = high_rows(board) as f32;
    if h > 0.0 {
        v += w.high * h + w.high2 * h * h / 10.0 + w.pending_high * vs.left as f32 * h / 10.0;
        if w.holes_high != 0.0 {
            v += w.holes_high * crate::bot::freestyle::hole_count(board) as f32 * h / 10.0;
        }
    }
    if w.dig_depth != 0.0 {
        v += w.dig_depth * dig_depth(board) as f32;
    }
    if w.has_runs() {
        let r = run_rows(board, !0);
        let k = [w.run_s, w.run_m, w.run_l, w.run_s_open, w.run_m_open, w.run_l_open];
        v += r.iter().zip(k).map(|(&r, k)| k * r as f32).sum::<f32>();
    }
    if marks != 0 && w.has_garuns() {
        let r = run_rows(board, marks);
        v += w.garun_s * r[0] as f32 + w.garun_m * r[1] as f32 + w.garun_l * r[2] as f32;
    }
    if marks != 0 && w.has_top() {
        let t = top_run(board, marks);
        v += w.frag * t.runs as f32;
        let h = tallest(board);
        if t.rows > 0 && h < 14 {
            let mut k = w.top_run * (t.rows - 1).min(5) as f32 * 0.65f32.powi(t.above as i32);
            if t.lowest {
                k += w.top_well * t.rows.min(6) as f32;
            }
            v += k * (1.0 - h as f32 / 14.0);
        }
    }
    if vs.left > 0 && w.pend_count != 0.0 {
        v += w.pend_count * waiting(queue, vs.left).count() as f32;
    }
    if vs.left > 0 && w.has_pend() {
        let m = waiting_rows(queue, vs.left);
        v += w.pend_s * m[0] as f32 + w.pend_m * m[1] as f32 + w.pend_l * m[2] as f32;
    }
    v
}
