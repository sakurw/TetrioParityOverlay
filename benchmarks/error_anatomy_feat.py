"""Error anatomy: features of a root position (board, hold, current + 5 next pieces, 7-bag set after the current piece).
shape_feats  numpy, geometry only (names in SHAPE)
move_feats   move generator, no net (names in MOVE): what every single piece can do and whether a T slot is left afterwards
    error_anatomy_feat.py <npz prefix> [...]     adds feat-<file> for every game file of error_anatomy.py (positions)"""
import os
import sys
import time

import numpy as np

import error_anatomy as E

SHAPE = ["min_h", "max_h", "mean_h", "std_h", "bump", "holes", "covered_cells", "hole_rows", "filled", "open_room", "col_top18", "well_depth",
         "slot_open", "slot_covered", "slot_open_miss1", "slot_top_y", "row_gap1", "row_gap2", "row_gap3", "parity",
         "t1", "t2", "t_visible", "bag_left_after5", "hold_T", "hold_I", "hold_empty", "hold_SZ", "need_pieces_to_T_need"]


def shape_feats(rows, hold, sq, g1, need):
    n = len(rows)
    occ = ((rows.astype(np.int32)[:, :, None] >> np.arange(10)) & 1).astype(np.int8)       # [n, 20, 10]
    ys = np.arange(1, 21)
    h = (occ * ys[None, :, None]).max(1)
    above = np.flip(np.cumsum(np.flip(occ, 1), 1), 1) - occ > 0                            # something filled higher in the column
    hole = (occ == 0) & above
    f = {}
    f["min_h"], f["max_h"], f["mean_h"], f["std_h"] = h.min(1), h.max(1), h.mean(1), h.std(1)
    f["bump"] = np.abs(np.diff(h, axis=1)).sum(1)
    f["holes"] = hole.sum(2).sum(1)
    f["covered_cells"] = ((occ == 1) & (np.cumsum(hole, 1) > 0)).sum((1, 2))
    f["hole_rows"] = hole.any(2).sum(1)
    f["filled"] = occ.sum((1, 2))
    f["open_room"] = (20 - h).sum(1)
    f["col_top18"] = (h >= 17).sum(1)
    side = np.stack([np.concatenate([np.full((n, 1), 20), h[:, :-1]], 1), np.concatenate([h[:, 1:], np.full((n, 1), 20)], 1)])
    f["well_depth"] = np.maximum(side.min(0) - h, 0).max(1)
    # T slot pattern pointing down: centre c, left, right and the cell below c empty, both cells beside the lower one filled
    c, l, r = occ[:, 1:, 1:9] == 0, occ[:, 1:, 0:8] == 0, occ[:, 1:, 2:10] == 0
    dn, dl, dr = occ[:, :-1, 1:9] == 0, occ[:, :-1, 0:8], occ[:, :-1, 2:10]
    up = np.concatenate([occ[:, 2:], np.zeros((n, 1, 10), np.int8)], 1)
    roof = (up[:, :, 0:8] + up[:, :, 2:10]) > 0
    clear = (occ[:, 1:].sum(2) == 7) | (occ[:, :-1].sum(2) == 9)
    base = c & l & r & dn & (dl == 1) & (dr == 1)
    shut = above[:, 1:, 1:9]
    f["slot_open"] = (base & roof & ~shut & clear[:, :, None]).sum((1, 2))
    f["slot_covered"] = (base & roof & shut).sum((1, 2))
    f["slot_open_miss1"] = (base & ~shut).sum((1, 2)) - f["slot_open"]
    f["slot_top_y"] = np.where(base & ~shut, np.arange(1, 20)[None, :, None], 0).max((1, 2))
    g = 10 - occ.sum(2)
    for k in (1, 2, 3):
        f[f"row_gap{k}"] = (g == k).sum(1)
    chk = (np.arange(20)[:, None] + np.arange(10)[None]) % 2
    f["parity"] = np.abs((occ * (2 * chk - 1)[None]).sum((1, 2)))
    seqt = np.concatenate([(hold[:, None] & 7) == 5, sq[:, :6] == 5], 1)
    cs = np.cumsum(seqt, 1)
    f["t1"] = np.where(cs[:, -1] >= 1, (cs >= 1).argmax(1), 7)
    f["t2"] = np.where(cs[:, -1] >= 2, (cs >= 2).argmax(1), 7)
    f["t_visible"] = cs[:, -1]
    b = g1.astype(np.int64)
    for k in range(1, 6):
        b = b & ~(1 << sq[:, k].astype(np.int64))
        b = np.where(b == 0, 127, b)
    left = ((b[:, None] >> np.arange(7)) & 1).sum(1)
    f["bag_left_after5"] = left
    f["hold_T"], f["hold_I"], f["hold_empty"], f["hold_SZ"] = hold == 5, hold == 0, hold == 7, (hold == 4) | (hold == 6)
    t_in = (b >> 5) & 1
    more = np.maximum(need - f["t_visible"], 0)
    first = np.where(t_in == 1, (left + 1) / 2, left + 4)                                 # expected place of the next unseen T
    f["need_pieces_to_T_need"] = np.where(more > 0, 6 + first + 7 * (more - 1), 6)
    return np.stack([np.asarray(f[k], np.float32) for k in SHAPE], 1)


MOVE = ["now_n", "now_mini", "now_tss", "now_tsd", "now_tst", "now_maxy", "now_lowy", "second_n", "second_any",
        *[f"n_{p}" for p in "ijlosz"], *[f"slot_{p}" for p in "ijlosz"], *[f"tsd_{p}" for p in "ijlosz"], *[f"clean_{p}" for p in "ijlosz"],
        "makers", "keepers", "bag_makers_share", "dead_pieces"]
OTHER = [0, 1, 2, 3, 4, 6]


def move_feats(C, rows, bag):
    """bag: set of the pieces that can come after the visible ones. All maxima are over the placements of ONE piece on this board."""
    torch, dev, n = C.torch, C.dev, len(rows)
    g, F = C.movegen(), torch.zeros(len(rows), len(MOVE), device=C.dev)
    t = g.expand(rows, torch.full((n,), 5, device=dev))
    o, k = t.owner.long(), t.kind.long()
    F[:, 0] = t.count
    F[:, 1:5] = torch.zeros(n * 4, device=dev).index_add_(0, o * 4 + k - 1, torch.ones(len(o), device=dev)).view(n, 4)
    y = t.maxy.float() + 1
    F[:, 5] = torch.zeros(n, device=dev).scatter_reduce_(0, o, y, "amax")
    F[:, 6] = torch.full((n,), 21., device=dev).scatter_reduce_(0, o, y, "amin")
    if len(o):                                                  # after the best T-spin: is there another slot at once
        u = torch.cat([g.expand(r, torch.full((len(r),), 5, device=dev), with_rows=False).count for r in t.rows.split(200000)]).float()
        F[:, 7] = torch.zeros(n, device=dev).scatter_reduce_(0, o, u, "amax")
        F[:, 8] = (F[:, 7] > 0).float()

    def holes(r):
        above, h = torch.zeros(len(r), dtype=torch.int32, device=dev), torch.zeros(len(r), dtype=torch.long, device=dev)
        r = r.int()
        for i in range(19, -1, -1):
            h += C.POP10[(above & ~r[:, i] & 1023).long()]
            above |= r[:, i]
        return h
    h0 = holes(rows)
    for i, p in enumerate(OTHER):
        c = g.expand(rows, torch.full((n,), p, device=dev))
        o = c.owner.long()
        F[:, 9 + i] = c.count
        if not len(o):
            continue
        tc, ts = [], []
        for r in c.rows.split(200000):
            e = g.expand(r, torch.full((len(r),), 5, device=dev), with_rows=False)
            tc.append(e.count.float())
            ts.append(torch.zeros(len(r), device=dev).index_add_(0, e.owner.long(), (e.kind >= 3).float()))
        tc, ts = torch.cat(tc), torch.cat(ts)
        clean = torch.cat([holes(r) for r in c.rows.split(200000)]) <= h0[o]
        F[:, 15 + i] = torch.zeros(n, device=dev).index_add_(0, o, (tc > 0).float())
        F[:, 21 + i] = torch.zeros(n, device=dev).index_add_(0, o, (ts > 0).float())
        F[:, 27 + i] = torch.zeros(n, device=dev).index_add_(0, o, (clean & (tc > 0)).float())
    s = F[:, 15:21] > 0
    inb = ((bag[:, None] >> torch.tensor(OTHER, device=dev)) & 1).bool()
    no = (F[:, 0] == 0)[:, None]
    F[:, 33] = (s & no).sum(1)                                  # pieces that make a slot where there is none
    F[:, 34] = (s & ~no).sum(1)                                 # pieces that can be placed without losing the slot
    F[:, 35] = (s & inb).sum(1) / inb.sum(1).clamp(min=1)
    F[:, 36] = (F[:, 9:15] == 0).sum(1)
    return F


def main():
    C, M, pl = E.setup()
    torch = C.torch
    for f in sorted(os.listdir(E.D)):
        if not any(f.startswith(p) for p in sys.argv[1:]) or not f.endswith(".npz") or f.endswith("tmp.npz"):
            continue
        out = os.path.join(E.D, "feat-" + f)
        if os.path.exists(out):
            continue
        t, z = time.time(), np.load(os.path.join(E.D, f))
        S = shape_feats(z["p_rows"], z["p_hold"].astype(int), z["p_sq"].astype(int), z["p_g1"].astype(int), z["p_need"].astype(int))
        T = lambda x, d=torch.long: torch.from_numpy(x).to(C.dev, d)  # noqa: E731
        r, sq, g1 = T(z["p_rows"], torch.int16), T(z["p_sq"]), T(z["p_g1"])
        bag = C.tail(g1, sq[:, 1:6])
        mv = []
        for i in torch.arange(len(r), device=C.dev).split(4096):
            E.stopped()
            mv.append(move_feats(C, r[i], bag[i]).cpu())
        np.savez(out[:-4] + ".tmp.npz", shape=S.astype(np.float16), move=torch.cat(mv).numpy().astype(np.float16))
        os.replace(out[:-4] + ".tmp.npz", out)
        print(time.strftime("%H:%M"), f, len(r), f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
