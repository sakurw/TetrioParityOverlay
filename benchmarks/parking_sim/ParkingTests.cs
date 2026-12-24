using System.Diagnostics;
using System.Numerics;
using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Tests;

/// <summary>
/// Tests of TSpinParking: independent full-rules pose replay, slot and essential placements kept, HOLD order, cancellation and
/// reuse against a fresh object, nothing assumed about unseen pieces, and one known small case per rule of the order.
/// </summary>
public static class ParkingTests
{
    private const int I = 0, J = 1, L = 2, O = 3, S = 4, T = 5, Z = 6, Empty = 7;

    private sealed class FreeBudget(int workers = 4) : ITSpinBudget
    {
        public int Workers => workers;
        public void WaitForChange(CancellationToken token) { }
    }

    private readonly record struct Pose(int Rotation, int X, int Y, byte Kind, int Lines, ContinuationStateKey After);

    private static readonly (int X, int Y)[][][] Cells = Enumerable.Range(0, 7)
        .Select(p => Enumerable.Range(0, 4).Select(r => ContinuationMoveGenerator.LocalCells(p, r)).ToArray()).ToArray();
    private static readonly (int X, int Y)[][][][] Kicks = Enumerable.Range(0, 7).Select(p => Enumerable.Range(0, 4).Select(r =>
        Enumerable.Range(1, 3).Select(d => p == O ? [] : ((int X, int Y)[])[(0, 0),
            .. ContinuationMoveGenerator.KickOffsets(p, r, (r + d) & 3, ContinuationRulesTable.TetrioCorrected)]).ToArray()).ToArray()).ToArray();

    public static void All(string? starts = null)
    {
        KnownSmallCasePerRule();
        HoldOrder();
        UnseenPiecesNeverAssumed();
        SelectionPersistenceAndHoles();
        LegalityAndSlotKept(starts);
        CancelAndReuse(starts);
    }

    private static void Must(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }

    private static void Note(string text) => Console.WriteLine("    " + text);

    private static ushort[] MakeRows(params ushort[] bottom)
    {
        var rows = new ushort[40];
        bottom.AsSpan(0, Math.Min(bottom.Length, 20)).CopyTo(rows);
        return rows;
    }

    /// <summary>Independent BFS pose list (spawn (3, 20), ceiling 20, TetrioCorrected kicks, ordinary line clears allowed).</summary>
    private static List<Pose> AllPoses(ushort[] rows, int piece)
    {
        const int W = 10, Ceil = 20, Off = 3, XSpan = W + 2 * Off, YSpan = 32;
        var list = new List<Pose>();
        var spin = new sbyte[4 * XSpan * YSpan];
        Array.Fill(spin, (sbyte)-1);
        var queue = new List<int>();
        bool Free(int r, int x, int y)
        {
            foreach (var (dx, dy) in Cells[piece][r])
            {
                var (cx, cy) = (x + dx, y + dy);
                if ((uint)cx >= W || (uint)cy >= rows.Length || (rows[cy] >> cx & 1) != 0) return false;
            }
            return true;
        }
        static int Index(int r, int x, int y) => (r * XSpan + x + Off) * YSpan + y + Off;
        void Reach(int r, int x, int y, sbyte mark)
        {
            var idx = Index(r, x, y);
            if (spin[idx] < 0) { spin[idx] = 0; queue.Add(idx); }
            spin[idx] |= mark;
        }
        if (!Free(0, 3, 20)) return list;
        Reach(0, 3, 20, 0);
        for (var q = 0; q < queue.Count; q++)
        {
            var (r, x, y) = (queue[q] / YSpan / XSpan, queue[q] / YSpan % XSpan - Off, queue[q] % YSpan - Off);
            if (Free(r, x - 1, y)) Reach(r, x - 1, y, 0);
            if (Free(r, x + 1, y)) Reach(r, x + 1, y, 0);
            if (Free(r, x, y - 1)) Reach(r, x, y - 1, 0);
            for (var d = 0; d < 3; d++)
            {
                var (to, tests) = ((r + d + 1) & 3, Kicks[piece][r][d]);
                for (var k = 0; k < tests.Length; k++)
                {
                    if (!Free(to, x + tests[k].X, y + tests[k].Y)) continue;
                    var up = k == 4 && ContinuationMoveGenerator.UpgradeOffset(r, to) is { } u && u == tests[k];
                    Reach(to, x + tests[k].X, y + tests[k].Y, (sbyte)(up ? 3 : 1));
                    break;
                }
            }
        }
        var after = new ushort[rows.Length];
        foreach (var idx in queue)
        {
            var (r, x, y) = (idx / YSpan / XSpan, idx / YSpan % XSpan - Off, idx % YSpan - Off);
            if (Free(r, x, y - 1) || Cells[piece][r].Max(c => c.Y) + y >= Ceil) continue;
            rows.CopyTo(after, 0);
            foreach (var (dx, dy) in Cells[piece][r]) after[y + dy] |= (ushort)(1 << (x + dx));
            var kept = 0;
            for (var row = 0; row < after.Length; row++) if (after[row] != 0x3FF) after[kept++] = after[row];
            var lines = after.Length - kept;
            Array.Clear(after, kept, lines);
            byte kind = 0;
            if (piece == T && lines > 0 && (spin[idx] & 1) != 0)
            {
                bool Filled(int cx, int cy) => (uint)cx >= W || cy < 0 || (rows[cy] >> cx & 1) != 0;
                var (px, py) = (x + 1, y + 1);
                var (tl, tr, bl, br) = (Filled(px - 1, py + 1), Filled(px + 1, py + 1), Filled(px - 1, py - 1), Filled(px + 1, py - 1));
                var front = r switch { 0 => tl && tr, 1 => tr && br, 2 => bl && br, _ => tl && bl };
                var corners = (tl ? 1 : 0) + (tr ? 1 : 0) + (bl ? 1 : 0) + (br ? 1 : 0);
                if (corners >= 3) kind = front || (spin[idx] & 2) != 0 ? (byte)(1 + Math.Min(lines, 3)) : (byte)1;
                else if (!Free(r, x - 1, y) && !Free(r, x + 1, y) && !Free(r, x, y + 1)) kind = 1;
            }
            list.Add(new Pose(r, x, y, kind, lines, ContinuationStateKey.Make(after, 0, 0)));
        }
        return list;
    }

    /// <summary>Replays a way step by step with AllPoses and checks every invariant of TSpinFind.</summary>
    private static TSpinRoot CheckWay(TSpinRoot root, TSpinFind f)
    {
        for (var i = 0; i < f.Placements; i++)
        {
            var before = TSpinWays.Play(root, f.Way, i) ?? throw new InvalidOperationException($"step {i}: Play returned null");
            var (piece, r, x, y, usesHold, clears) = f.Way[i];
            if (!root.HoldKnown) Must(!usesHold, "HOLD used when HoldKnown is false");
            if (i == 0 && root.HoldUsed) Must(!usesHold, "HOLD used at step 0 when HoldUsed is true");
            var poses = AllPoses(before.Rows, piece);
            var match = poses.Where(p => p.Rotation == r && p.X == x && p.Y == y).ToList();
            Must(match.Count == 1, $"step {i}: pose ({piece}, r={r}, x={x}, y={y}) count={match.Count}");
            var pose = match[0];
            Must(clears == (pose.Lines > 0), $"step {i}: clear bit");
            if (i < f.Placements - 1) Must(pose.Kind == 0, $"step {i}: clearing T-spin before the last placement");
            else Must(f.Kind == (pose.Kind > 1 ? 2 : 1) && f.Lines == pose.Lines && pose.Kind != 0, "final T-spin kind and lines");
        }
        Must(TSpinWays.Facts(root, f.Way, f.Placements) == f.Facts, "facts mismatch");
        return TSpinWays.Play(root, f.Way, f.Placements) ?? throw new InvalidOperationException("final Play returned null");
    }

    /// <summary>Checks every contract requirement of a ParkedTSpin against its input find and essential bits.</summary>
    private static void CheckParked(TSpinRoot root, TSpinFind source, byte essential, ParkedTSpin parked)
    {
        var n = source.Placements;
        var normEss = (byte)((essential | (1 << (n - 1))) & ((1 << n) - 1));
        Must(parked.Essential == normEss, "essential mask");
        Must(parked.LaterFree == (byte)(~normEss & ((1 << n) - 1) & ~1), "later free mask");
        Must(parked.ShownMask == (byte)(normEss | 1), "shown mask");
        Must(parked.Find.Placements == n && parked.Find.Kind == source.Kind && parked.Find.Lines == source.Lines, "slot kind/lines/length kept");

        // Essential placements (including the T-spin slot at n - 1) stay fixed at their exact coordinates.
        for (var i = 0; i < n; i++)
        {
            if ((normEss >> i & 1) == 0) continue;
            var (sp, sr, sx, sy, _, _) = source.Way[i];
            var (gp, gr, gx, gy, _, _) = parked.Way[i];
            Must(sp == gp && sr == gr && sx == gx && sy == gy, $"essential step {i} moved");
        }

        var playedAfter = CheckWay(root, parked.Find);
        Must(SameExact(playedAfter, parked.After), "After position differs from replayed way");

        var h = ParkingReasons.Hygiene(parked.After.Rows);
        Must(parked.Reasons.Holes == h.Holes && parked.Reasons.MaxHeight == h.MaxHeight
            && parked.Reasons.HeightSquaredSum == h.HeightSquaredSum && parked.Reasons.Roughness == h.Roughness, "hygiene reasons");

        switch (parked.Next.Kind)
        {
            case NextTSpinKind.None:
                Must(parked.Next.ConcreteFind is null && parked.Next.Slot is null, "None carries data");
                Must(parked.Reasons.NextFullRank == 0 && parked.Reasons.ReadySlotRank == 0, "None reasons");
                break;
            case NextTSpinKind.Concrete:
                Must(TSpinParking.HasVisibleT(parked.After), "Concrete NextTSpin without a visible T");
                Must(parked.Next.ConcreteFind is { Kind: 2 }, "Concrete NextTSpin must be a full T-spin");
                CheckWay(parked.After, parked.Next.ConcreteFind!.Value);
                Must(parked.Reasons.NextFullRank == (parked.Next.ConcreteFind.Value.Lines >= 2 ? 2 : 1)
                    && parked.Reasons.NextPlacements == parked.Next.ConcreteFind.Value.Placements
                    && parked.Reasons.NextLines == parked.Next.ConcreteFind.Value.Lines
                    && parked.Reasons.ReadySlotRank == 0, "Concrete reasons");
                break;
            case NextTSpinKind.WaitingSlot:
                Must(!TSpinParking.HasVisibleT(parked.After), "WaitingSlot returned while a T is visible");
                Must(parked.Next.ConcreteFind is null && parked.Next.Slot is { Kind: 2 }, "WaitingSlot fields");
                var slot = parked.Next.Slot!.Value;
                var tPoses = AllPoses(parked.After.Rows, T);
                Must(tPoses.Any(p => p.Rotation == slot.Rotation && p.X == slot.X && p.Y == slot.Y && p.Kind >= 2 && p.Lines == slot.Lines),
                    "WaitingSlot is not a reachable full T-spin on After");
                Must(parked.Reasons.NextFullRank == 0 && parked.Reasons.ReadySlotRank == (slot.Lines >= 2 ? 2 : 1)
                    && parked.Reasons.ReadySlotLines == slot.Lines, "WaitingSlot reasons");
                break;
        }
    }

    private static bool SameExact(TSpinRoot a, TSpinRoot b) =>
        a.Current == b.Current && a.Hold == b.Hold && a.HoldUsed == b.HoldUsed && a.HoldKnown == b.HoldKnown
        && a.Rows.AsSpan(0, 20).SequenceEqual(b.Rows.AsSpan(0, 20)) && a.Next.AsSpan().SequenceEqual(b.Next);

    /// <summary>A known small hand-checked board per rule in the lexicographic order (1a, 1b, 1c, 2a, 2b, 3a, 3b, 3c).</summary>
    public static void KnownSmallCasePerRule()
    {
        var parking = new TSpinParking(1);
        var budget = TimeSpan.FromSeconds(2);

        // Shared 5-row scaffold: TSD #1 is ready at (r=2, X=7, Y=2) clearing rows 2..3 (767, 127) with overhang (7, 4) = 128.
        // Underneath sit rows 0..1 = (1021, 1016): a TSD #2 cavity at (r=2, X=0, Y=0) missing only its top-right overhang at (2, 2)
        // after the 2-line clear, i.e. cell (2, 4) before the clear. Placing O at (X=1, Y=3) -> cells (2..3, 4..5) supplies (2, 4)
        // while adding 1 overhang hole, so Rule 3 alone would put O flat on cols 4..5 instead.
        var baseRows = MakeRows(1021, 1016, 767, 127, 128);
        TSpinFind BadWitness(TSpinRoot r)
        {
            // Witness parks O at cols 4..5 (X=3, Y=3 -> cells (4..5, 4..5), 0 new holes, no TSD #2 overhang) then spins T at (2, 7, 2).
            var w = default(TSpinWay).With(0, O, 0, 3, 3, false, false).With(1, T, 2, 7, 2, false, true);
            return new TSpinFind(w, 2, 2, 2, TSpinWays.Facts(r, w, 2));
        }

        // Rule (1a): 2nd T is visible -> chooses O at (X=1, Y=3) to unlock concrete 1-step full TSD #2 despite overhang hole.
        var root1a = new TSpinRoot(baseRows, O, Empty, true, true, [T, T]);
        var res1a = parking.Park(root1a, BadWitness(root1a), essential: 0b10, budget)!;
        CheckParked(root1a, BadWitness(root1a), 0b10, res1a);
        Must(res1a.PresentPlace is { Piece: O, Rotation: 0, X: 1, Y: 3, UsesHold: false }, $"Rule 1a place: {res1a.PresentPlace}");
        Must(res1a.Next.Kind == NextTSpinKind.Concrete && res1a.Reasons is { NextFullRank: 2, NextPlacements: 1, NextLines: 2 }, "Rule 1a concrete TSD");

        // Rule (1b): concrete double/triple (2 placements) beats concrete single (1 placement).
        // Row 0 = 1021 (only col 1 empty), Row 1 = 920 (cols 0..2 and cols 5..6 empty), Row 4 = 132 (overhangs (2,4) and (7,4)).
        // Witness seals cols 5..6 from above with horizontal I at (X=3, Y=2), leaving only a 1-step TSS; parking I away from cols 5..6
        // lets After.Current=O fill (5..6, 1..2) and After.Hold=T spin a 2-step full TSD.
        var rows1b = MakeRows(1021, 920, 767, 127, 128 | 4);
        var root1b = new TSpinRoot(rows1b, I, T, true, true, [T, O]);
        var w1bBad = default(TSpinWay).With(0, I, 0, 3, 2, false, false).With(1, T, 2, 7, 2, false, true);
        var f1bBad = new TSpinFind(w1bBad, 2, 2, 2, TSpinWays.Facts(root1b, w1bBad, 2));
        _ = CheckWay(root1b, f1bBad);
        var badPark1b = parking.Park(root1b, f1bBad, essential: 0b11, budget)!;
        Must(badPark1b.Reasons is { NextFullRank: 1, NextPlacements: 1 }, $"1b forced witness expected 1-step TSS, got {badPark1b.Reasons}");
        var res1b = parking.Park(root1b, f1bBad, essential: 0b10, budget)!;
        CheckParked(root1b, f1bBad, 0b10, res1b);
        Must(res1b.Reasons is { NextFullRank: 2, NextPlacements: 2, NextLines: 2 }, $"Rule 1b expected 2-step TSD over 1-step TSS, got {res1b.Reasons}");

        // Rule (1c): fewer pieces within concrete double/triple (1-placement TSD beats 2-placement TSD).
        // On baseRows (overhang (2,2) NOT present yet), with Current = O, Hold = T, HoldUsed = true, Next = [T, O]:
        //   - Step 0 O at (X=1, Y=3) builds the (2,2) overhang now -> After spins Held T immediately in 1 placement!
        //   - Step 0 O at (X=3, Y=3) leaves (2,2) missing -> After must place After.Current=O at (X=1, Y=1) first, then spin Held T in 2 placements!
        var root1c = new TSpinRoot(baseRows, O, T, true, true, [T, O]);
        var w1cSlow = default(TSpinWay).With(0, O, 0, 3, 3, false, false).With(1, T, 2, 7, 2, false, true);
        var f1cSlow = new TSpinFind(w1cSlow, 2, 2, 2, TSpinWays.Facts(root1c, w1cSlow, 2));
        var forcedSlow1c = parking.Park(root1c, f1cSlow, essential: 0b11, budget)!;
        Must(forcedSlow1c.Reasons is { NextFullRank: 2, NextPlacements: 2 }, $"1c slow witness expected 2-step TSD, got {forcedSlow1c.Reasons}");
        var res1c = parking.Park(root1c, f1cSlow, essential: 0b10, budget)!;
        CheckParked(root1c, f1cSlow, 0b10, res1c);
        Must(res1c.PresentPlace is { Piece: O, X: 1, Y: 3 } && res1c.Reasons is { NextFullRank: 2, NextPlacements: 1 },
            $"Rule 1c expected 1-step TSD, got {res1c.Reasons}");

        // Rule (2a): no 2nd T visible -> chooses ready waiting full TSD slot over flat 0-new-hole board.
        var root2a = new TSpinRoot(baseRows, O, Empty, true, true, [T]);
        var res2a = parking.Park(root2a, BadWitness(root2a), essential: 0b10, budget)!;
        CheckParked(root2a, BadWitness(root2a), 0b10, res2a);
        Must(res2a.PresentPlace is { Piece: O, X: 1, Y: 3 }, $"Rule 2a place: {res2a.PresentPlace}");
        Must(res2a.Next.Kind == NextTSpinKind.WaitingSlot && res2a.Next.Slot is { Rotation: 2, X: 0, Y: 0, Kind: 2, Lines: 2 }
            && res2a.Reasons.ReadySlotRank == 2, "Rule 2a waiting TSD slot");

        // Rule (2b): ready waiting TSD slot (ReadySlotRank = 2) beats ready waiting TSS slot (ReadySlotRank = 1), which beats no slot (0).
        // Row 0 = 989 misses both col 1 and col 5, so overhang O at (X=1, Y=3) builds a 1-line waiting TSS slot rather than a TSD.
        var rows2b = MakeRows(989, 1016, 767, 127, 128);
        var root2b = new TSpinRoot(rows2b, O, Empty, true, true, [T]);
        var res2b = parking.Park(root2b, BadWitness(root2b), essential: 0b10, budget)!;
        CheckParked(root2b, BadWitness(root2b), 0b10, res2b);
        Must(res2b.Next.Kind == NextTSpinKind.WaitingSlot && res2b.Reasons is { ReadySlotRank: 1, ReadySlotLines: 1 },
            $"Rule 2b waiting TSS slot: {res2b.Reasons}");
        Must(res2a.Reasons.IsBetterThan(res2b.Reasons), "Rule 2: waiting TSD slot ranks ahead of waiting TSS slot");

        // Rule (3a): fewer holes (no next T-spin, no waiting slot).
        // Board [767, 127, 129]: col 0 has 1 block at (0, 2) above the 2 cleared rows. Free piece S (piece 4):
        // Way.Low witness puts S(r=0) at (X=1, Y=1) -> cells (1,2),(2,2),(2,3),(3,3), leaving 1 buried hole at (3, 2) (Holes = 1 on After).
        // Vertical S(r=1) at (X=-1, Y=2) -> cells (0,3),(0,4),(1,2),(1,3) sits flush on (0, 2) and row 1 with 0 holes on After!
        var rows3a = MakeRows(767, 127, 128 | 1);
        var root3a = new TSpinRoot(rows3a, S, Empty, true, true, [T]);
        var w3aHole = default(TSpinWay).With(0, S, 0, 1, 1, false, false).With(1, T, 2, 7, 0, false, true);
        var f3aHole = new TSpinFind(w3aHole, 2, 2, 2, TSpinWays.Facts(root3a, w3aHole, 2));
        var res3a = parking.Park(root3a, f3aHole, essential: 0b10, budget)!;
        CheckParked(root3a, f3aHole, 0b10, res3a);
        Must(res3a.Reasons is { NextFullRank: 0, ReadySlotRank: 0, Holes: 0 }, $"Rule 3a expected 0 holes, got {res3a.Reasons}");

        // Rule (3b): lower (Holes tie at 0; horizontal I at height 1 beats vertical I at height 4; and when MaxHeight ties, lower HeightSquaredSum wins).
        var rows3b = MakeRows(767, 127, 128);
        var root3b = new TSpinRoot(rows3b, I, Empty, true, true, [T]);
        var w3bTall = default(TSpinWay).With(0, I, 1, -2, 2, false, false).With(1, T, 2, 7, 0, false, true); // vertical I in col 0
        var f3bTall = new TSpinFind(w3bTall, 2, 2, 2, TSpinWays.Facts(root3b, w3bTall, 2));
        var res3b = parking.Park(root3b, f3bTall, essential: 0b10, budget)!;
        CheckParked(root3b, f3bTall, 0b10, res3b);
        Must(res3b.Reasons is { Holes: 0, MaxHeight: 1, HeightSquaredSum: 5 }, $"Rule 3b horizontal I expected MaxHeight=1, Sq=5, got {res3b.Reasons}");

        // Rule (3b-ii): MaxHeight tied at 4 (col 6 already has height 4 after clear, cols 4..5 have shelf height 2 after clear),
        // O on floor cols 0..1 (heights 2,2 -> Sq = 4+4 + 4+4 + 16 + 1 = 33) beats O on shelf cols 4..5 (heights 4,4 -> Sq = 16+16 + 16 + 1 = 49)!
        var rows3bTie = MakeRows(767, 127, 128 | 16 | 32 | 64, 16 | 32 | 64, 64, 64);
        var root3bTie = new TSpinRoot(rows3bTie, O, Empty, true, true, [T]);
        var w3bShelf = default(TSpinWay).With(0, O, 0, 3, 3, false, false).With(1, T, 2, 7, 0, false, true); // O on shelf cols 4..5 -> height 4
        var f3bShelf = new TSpinFind(w3bShelf, 2, 2, 2, TSpinWays.Facts(root3bTie, w3bShelf, 2));
        var res3bTie = parking.Park(root3bTie, f3bShelf, essential: 0b10, budget)!;
        CheckParked(root3bTie, f3bShelf, 0b10, res3bTie);
        Must(res3bTie.Reasons is { Holes: 0, MaxHeight: 4, HeightSquaredSum: 33 }, $"Rule 3b-ii expected floor placement Sq=33, got {res3bTie.Reasons}");

        // Rule (3c): flatter (Holes=0, MaxHeight=2, HeightSquaredSum=13 all tie; adjacent cols 1..2 gives Roughness=4 vs detached cols 3..4 Roughness=8).
        var rows3c = MakeRows(767, 127, 128 | 1, 1); // col 0 has height 2 after clear; col 7 has height 1 after clear
        var root3c = new TSpinRoot(rows3c, O, Empty, true, true, [T]);
        var w3cBumpy = default(TSpinWay).With(0, O, 0, 2, 1, false, false).With(1, T, 2, 7, 0, false, true); // O on cols 3..4
        var f3cBumpy = new TSpinFind(w3cBumpy, 2, 2, 2, TSpinWays.Facts(root3c, w3cBumpy, 2));
        var res3c = parking.Park(root3c, f3cBumpy, essential: 0b10, budget)!;
        CheckParked(root3c, f3cBumpy, 0b10, res3c);
        Must(res3c.PresentPlace is { Piece: O, X: 0, Y: 1 } && res3c.Reasons is { Holes: 0, MaxHeight: 2, HeightSquaredSum: 13, Roughness: 4 },
            $"Rule 3c expected flat cols 1..2 Roughness=4, got {res3c.PresentPlace} {res3c.Reasons}");

        // Later free piece (k = 3, steps 0 and 1 both free, essential = 0b100): step 0 gets a place, step 1 is marked in LaterFree (0b010)
        // and omitted from ShownMask (0b101), while a full replayed witness completion keeps TSD #1 and unlocks concrete 1-step TSD #2.
        var rootLater = new TSpinRoot(baseRows, I, Empty, true, true, [O, T, T]);
        var wLater = default(TSpinWay).With(0, I, 0, 3, 2, false, false).With(1, O, 0, 3, 4, false, false).With(2, T, 2, 7, 2, false, true);
        var fLater = new TSpinFind(wLater, 3, 2, 2, TSpinWays.Facts(rootLater, wLater, 3));
        var resLater = parking.Park(rootLater, fLater, essential: 0b100, budget)!;
        CheckParked(rootLater, fLater, 0b100, resLater);
        Must(resLater is { PresentIsFree: true, LaterFree: 0b010, ShownMask: 0b101 } && resLater.Reasons is { NextFullRank: 2, NextPlacements: 1 },
            $"Later free piece case: {resLater.LaterFree} / {resLater.Reasons}");

        Note("known small cases passed for rules 1a, 1b, 1c, 2a, 2b, 3a, 3b, 3c and later-free mask");
    }

    /// <summary>HOLD rules: HoldUsed lock at step 0, HoldKnown=false, empty HOLD draw, and swapping at step 0 to save a piece for Spin #2.</summary>
    public static void HoldOrder()
    {
        var parking = new TSpinParking(2);
        var budget = TimeSpan.FromSeconds(2);

        // Flat board above cleared rows 0..1: Current = S (always leaves >= 1 hole on a completely flat surface!), Hold = I (lays flat at height 1, 0 holes!).
        var flat = MakeRows(767, 127, 128);
        var wNoHold = default(TSpinWay).With(0, S, 0, 0, 1, false, false).With(1, T, 2, 7, 0, false, true);

        // H1: HoldUsed = false -> swaps S into HOLD and places I horizontally (0 holes, After.Hold == S).
        var rootFreeHold = new TSpinRoot(flat, S, I, HoldUsed: false, HoldKnown: true, [T]);
        var findFreeHold = new TSpinFind(wNoHold, 2, 2, 2, TSpinWays.Facts(rootFreeHold, wNoHold, 2));
        var parkedSwap = parking.Park(rootFreeHold, findFreeHold, essential: 0b10, budget)!;
        CheckParked(rootFreeHold, findFreeHold, 0b10, parkedSwap);
        Must(parkedSwap.PresentPlace is { Piece: I, UsesHold: true } && parkedSwap.After.Hold == S && parkedSwap.Reasons.Holes == 0,
            "HoldUsed=false should swap S with held I for 0 holes");

        // H2: HoldUsed = true on the exact same board -> forbidden from pressing HOLD at step 0; must place S without HOLD.
        var rootLocked = rootFreeHold with { HoldUsed = true };
        var findLocked = new TSpinFind(wNoHold, 2, 2, 2, TSpinWays.Facts(rootLocked, wNoHold, 2));
        var parkedLocked = parking.Park(rootLocked, findLocked, essential: 0b10, budget)!;
        CheckParked(rootLocked, findLocked, 0b10, parkedLocked);
        Must(parkedLocked.PresentPlace is { Piece: S, UsesHold: false } && parkedLocked.After.Hold == I, "HoldUsed=true used HOLD");

        // H3: HoldKnown = false -> never uses HOLD at any step, even if Hold byte happens to be I or T.
        var rootUnknown = new TSpinRoot(flat, S, I, HoldUsed: false, HoldKnown: false, [T, T]);
        var findUnknown = new TSpinFind(wNoHold, 2, 2, 2, TSpinWays.Facts(rootUnknown, wNoHold, 2));
        var parkedUnknown = parking.Park(rootUnknown, findUnknown, essential: 0b10, budget)!;
        CheckParked(rootUnknown, findUnknown, 0b10, parkedUnknown);
        Must(!parkedUnknown.PresentPlace.UsesHold && !parkedUnknown.After.HoldKnown && (parkedUnknown.Find.Facts & TSpinFacts.Hold) == 0,
            "HoldKnown=false used HOLD");

        // H4: Empty HOLD (Hold = 7): Current = S, Hold = 7, Next = [I, T] -> stores S into empty HOLD and places I cleanly at step 0!
        var rootEmptyHold = new TSpinRoot(flat, S, Empty, HoldUsed: false, HoldKnown: true, [I, T]);
        var wEmptyNoHold = default(TSpinWay).With(0, S, 0, 0, 1, false, false).With(1, T, 2, 7, 0, true, true); // witness placed S then held I to spin T
        var findEmptyHold = new TSpinFind(wEmptyNoHold, 2, 2, 2, TSpinWays.Facts(rootEmptyHold, wEmptyNoHold, 2));
        var parkedEmpty = parking.Park(rootEmptyHold, findEmptyHold, essential: 0b10, budget)!;
        CheckParked(rootEmptyHold, findEmptyHold, 0b10, parkedEmpty);
        Must(parkedEmpty.PresentPlace is { Piece: I, UsesHold: true } && parkedEmpty.After.Hold == S && parkedEmpty.Reasons.Holes == 0,
            "Empty HOLD should store S and place Next[0]=I");

        Note("HOLD order tests passed (swap, HoldUsed, HoldKnown=false, empty HOLD)");
    }

    /// <summary>Nothing invented about unseen pieces: 0 unseen Ts assumed, exhausted Next stays unknown, doomed slots rejected.</summary>
    public static void UnseenPiecesNeverAssumed()
    {
        var parking = new TSpinParking(2);
        var budget = TimeSpan.FromSeconds(2);

        // U1: Ready TSD slot waiting on After, Next exhausted right at T #1 -> After.Current == 7, After.Next == [], WaitingSlot (never Concrete).
        var baseRows = MakeRows(1021, 1016, 767, 127, 128);
        var rootExhausted = new TSpinRoot(baseRows, O, Empty, true, true, [T]);
        var way = default(TSpinWay).With(0, O, 0, 1, 3, false, false).With(1, T, 2, 7, 2, false, true);
        var find = new TSpinFind(way, 2, 2, 2, TSpinWays.Facts(rootExhausted, way, 2));
        var resU1 = parking.Park(rootExhausted, find, essential: 0b10, budget)!;
        CheckParked(rootExhausted, find, 0b10, resU1);
        Must(resU1.After.Current == Empty && resU1.After.Next.Length == 0 && resU1.Next.Kind == NextTSpinKind.WaitingSlot,
            "exhausted Next must leave After.Current=7 and return WaitingSlot, not Concrete");

        // U2: HoldKnown = false with Hold byte set to T (5) -> hidden T in HOLD must NEVER be treated as visible for Concrete NextTSpin!
        var rootHiddenHoldT = new TSpinRoot(baseRows, O, T, false, HoldKnown: false, [T]);
        var findU2 = new TSpinFind(way, 2, 2, 2, TSpinWays.Facts(rootHiddenHoldT, way, 2));
        var resU2 = parking.Park(rootHiddenHoldT, findU2, essential: 0b10, budget)!;
        CheckParked(rootHiddenHoldT, findU2, 0b10, resU2);
        Must(!TSpinParking.HasVisibleT(resU2.After) && resU2.Next.Kind != NextTSpinKind.Concrete,
            "HoldKnown=false must not assume Hold=T is visible");

        // U3: A ready TSD slot near the ceiling that After's 5 visible I pieces cannot avoid destroying:
        // on After, cols 3..9 have height >= 17, row 17 has bits 2, 4, 7 filled (max empty run = 2, so 0 horizontal I's fit on row 17),
        // no vertical I fits anywhere above the slot (only 3 rows 17..19 exist below ceiling 20), and rows 18..19 hold at most 4
        // horizontal I's in total (< 5 mandatory I placements). Must NOT claim WaitingSlot.
        var high = new ushort[40];
        for (var y = 0; y < 15; y++) high[y] = 1007;
        high[15] = 1021;
        high[16] = 1016;
        high[17] = 767;
        high[18] = 127;
        high[19] = 128 | 16 | 4;
        var rootDoomed = new TSpinRoot(high, T, I, false, true, [I, I, I, I, I]);
        var wSpinNow = default(TSpinWay).With(0, T, 2, 7, 17, false, true);
        var fSpinNow = new TSpinFind(wSpinNow, 1, 2, 2, TSpinFacts.None);
        var resU3 = parking.Park(rootDoomed, fSpinNow, essential: 0b1, budget)!;
        CheckParked(rootDoomed, fSpinNow, 0b1, resU3);
        Must(resU3.Next.Kind == NextTSpinKind.None && resU3.Reasons.ReadySlotRank == 0,
            $"Doomed high slot killed by 5 visible I pieces must not claim WaitingSlot: {resU3.Next}");

        Note("unseen-piece honesty tests passed");
    }

    /// <summary>Select rules: HOLD as parking place, pair (this, next) double/triple preference, no hole creation, and keeping plan across turns.</summary>
    public static void SelectionPersistenceAndHoles()
    {
        var parking = new TSpinParking(2);
        var budget = TimeSpan.FromSeconds(2);

        // 1. HOLD as a parking place + keeping chosen 4-step TSD plan over turns instead of settling for 1-step TSS:
        // Board [1021, 920, 4]: T(r=2, X=0, Y=0) right now is a 1-step full TSS (clears row 0 only);
        // parking Current=T into HOLD (UsesHold=true), placing Hold=O at (X=4, Y=0) to fill cols 5..6 of row 1,
        // parking two I pieces cleanly, and swapping T back out of HOLD yields a 0-hole 4-step full TSD.
        var rowsHold = MakeRows(1021, 920, 4);
        var root0 = new TSpinRoot(rowsHold, T, O, HoldUsed: false, HoldKnown: true, [I, I, J, L]);
        var wTss1 = default(TSpinWay).With(0, T, 2, 0, 0, false, true);
        var fTss1 = new TSpinFind(wTss1, 1, 2, 1, TSpinWays.Facts(root0, wTss1, 1));
        _ = CheckWay(root0, fTss1);

        var wTsd4 = default(TSpinWay)
            .With(0, O, 0, 4, 0, true, false)
            .With(1, I, 0, 6, 1, false, false)
            .With(2, I, 0, 6, 2, false, false)
            .With(3, T, 2, 0, 0, true, true);
        var fTsd4 = new TSpinFind(wTsd4, 4, 2, 2, TSpinWays.Facts(root0, wTsd4, 4));
        _ = CheckWay(root0, fTsd4);

        var store0 = new TSpinFindStore(root0);
        store0.Found([fTss1, fTsd4]);
        parking.ResetPlan();
        var sel0 = parking.Select(store0, budget)!;
        CheckWay(root0, sel0.Find);
        Must(sel0.Find is { Kind: 2, Lines: 2 } && sel0.PresentPlace is { Piece: O, UsesHold: true },
            $"Expected T parked in HOLD for TSD over 1-step TSS, got {sel0.Find} / {sel0.PresentPlace}");

        // Next turn after playing sel0.PresentPlace: Select keeps the committed TSD slot across turns.
        var root1 = TSpinWays.Play(root0, sel0.Way, 1)!;
        var nextStore = store0.After(root1);
        var sel1 = parking.Select(nextStore, budget)!;
        CheckWay(root1, sel1.Find);
        var t1 = sel1.Way[sel1.Find.Placements - 1];
        Must(sel1.Find is { Kind: 2, Lines: 2 } && t1 is { Rotation: 2, X: 0, Y: 0 },
            $"Expected kept TSD plan at (2, 0, 0), got {sel1.Find} at ({t1.Rotation}, {t1.X}, {t1.Y})");

        // 2. Do not create speculative multi-step holes when T2 is several setup steps away.
        var rows3a = MakeRows(767, 127, 128 | 1);
        var rootNoHole = new TSpinRoot(rows3a, S, Empty, true, true, [T, J, L, O, T]);
        var wHole = default(TSpinWay).With(0, S, 0, 1, 1, false, false).With(1, T, 2, 7, 0, false, true);
        var fHole = new TSpinFind(wHole, 2, 2, 2, TSpinWays.Facts(rootNoHole, wHole, 2));
        var cleanRes = parking.Park(rootNoHole, fHole, essential: 0b10, budget)!;
        CheckParked(rootNoHole, fHole, 0b10, cleanRes);
        Must(cleanRes.Reasons.Holes == 0, $"Expected 0 holes when T2 is several steps away, got {cleanRes.Reasons}");

        Note("selection, HOLD parking, plan persistence, and hole guard tests passed");
    }

    /// <summary>Full-rules replay and slot preservation across built-in diverse positions (and an external states file if given).</summary>
    public static void LegalityAndSlotKept(string? starts = null)
    {
        var roots = LoadOrDefaultRoots(starts);
        var parking = new TSpinParking(4);
        var patternSearch = new TSpinPatternSearch();
        var budget = TimeSpan.FromSeconds(1);
        int positions = 0, checkedFinds = 0, checkedPatterns = 0, concreteNext = 0, waitingNext = 0, freeReparked = 0;

        using var core = TSpinCompleteCoreA1.IsSupported ? new TSpinCompleteCoreA1(4) : null;
        foreach (var root in roots)
        {
            positions++;
            // Stage 1 patterns
            var pSink = new PatternList();
            patternSearch.Run(root, 5, 2, pSink, CancellationToken.None);
            foreach (var pat in pSink.Items.Take(10))
            {
                var res = parking.Park(root, pat, budget);
                Must(res is not null, "pattern failed to park");
                CheckParked(root, new TSpinFind(pat.Way, pat.Placements, pat.Kind, pat.Lines, pat.Facts), pat.Essential, res!);
                checkedPatterns++;
                if (res!.Next.Kind == NextTSpinKind.Concrete) concreteNext++;
                else if (res.Next.Kind == NextTSpinKind.WaitingSlot) waitingNext++;
            }

            if (core is null) continue;
            var store = new TSpinFindStore(root);
            core.Run(root, 4, store, new FreeBudget(4), CancellationToken.None);
            var all = store.ToArray();
            for (var i = 0; i < all.Length; i += Math.Max(1, all.Length / 12))
            {
                var f = all[i];
                var (ess, _) = patternSearch.Describe(root, f);
                var res = parking.Park(root, f, ess, budget);
                Must(res is not null, "core find failed to park");
                CheckParked(root, f, ess, res!);
                // Also verify that at least one completion of later free pieces keeps the T-spin (res.Find itself is that completion).
                if (res!.PresentIsFree) freeReparked++;
                if (res.Next.Kind == NextTSpinKind.Concrete) concreteNext++;
                else if (res.Next.Kind == NextTSpinKind.WaitingSlot) waitingNext++;
                checkedFinds++;
            }

            if (store.Count > 0)
            {
                var sel = parking.Select(store, budget);
                Must(sel is not null, "Select returned null on non-empty store");
                CheckWay(root, sel!.Find);
            }
        }

        Note($"{positions} positions, {checkedFinds} finds and {checkedPatterns} patterns replayed (free step-0: {freeReparked}, concrete T2: {concreteNext}, waiting slot: {waitingNext})");
        Must(checkedPatterns + checkedFinds >= 20, "too few ways checked");
    }

    /// <summary>Random cancellation, zero/pre-cancelled budgets, 1 vs 4 threads determinism, and reuse against a fresh TSpinParking.</summary>
    public static void CancelAndReuse(string? starts = null)
    {
        var roots = LoadOrDefaultRoots(starts).Take(16).ToList();
        var reused = new TSpinParking(4);
        var single = new TSpinParking(1);
        var patternSearch = new TSpinPatternSearch();
        var rng = new Random(17);
        int cancelledCalls = 0, partialValid = 0, comparedFresh = 0;
        var cancelReturnMs = new List<double>();

        foreach (var root in roots)
        {
            var pSink = new PatternList();
            patternSearch.Run(root, 5, 2, pSink, CancellationToken.None);
            if (pSink.Items.Count == 0) continue;
            var pat = pSink.Items[0];
            var find = new TSpinFind(pat.Way, pat.Placements, pat.Kind, pat.Lines, pat.Facts);

            // 1. Pre-cancelled token returns null immediately and leaves no state behind.
            using (var pre = new CancellationTokenSource())
            {
                pre.Cancel();
                Must(reused.Park(root, find, pat.Essential, TimeSpan.FromSeconds(1), pre.Token) is null, "pre-cancelled token must return null");
            }

            // 2. Zero budget still verifies and returns a legal way without throwing.
            var zero = reused.Park(root, find, pat.Essential, TimeSpan.Zero, CancellationToken.None);
            Must(zero is not null, "zero budget on legal find");
            CheckParked(root, find, pat.Essential, zero!);

            // 3. Random mid-search cancellation on a separate timer thread.
            for (var round = 0; round < 3; round++)
            {
                using var cts = new CancellationTokenSource();
                var delayMs = rng.NextDouble() * 2.0;
                long cancelAt = 0;
                var stopper = new Thread(() =>
                {
                    var t0 = Stopwatch.GetTimestamp();
                    while (Stopwatch.GetElapsedTime(t0).TotalMilliseconds < delayMs) Thread.SpinWait(40);
                    cancelAt = Stopwatch.GetTimestamp();
                    cts.Cancel();
                });
                stopper.Start();
                var cutRes = reused.Park(root, find, pat.Essential, TimeSpan.FromSeconds(5), cts.Token);
                var backAt = Stopwatch.GetTimestamp();
                stopper.Join();
                cancelledCalls++;
                if (cancelAt > 0 && backAt > cancelAt)
                    cancelReturnMs.Add(Stopwatch.GetElapsedTime(cancelAt, backAt).TotalMilliseconds);
                if (cutRes is not null)
                {
                    CheckParked(root, find, pat.Essential, cutRes);
                    partialValid++;
                }
            }

            // 4. Reuse of the cancelled object must match a brand-new TSpinParking(4) and TSpinParking(1) bit for bit.
            var fromReused = reused.Park(root, find, pat.Essential, TimeSpan.FromSeconds(5), CancellationToken.None)!;
            var fromFresh = new TSpinParking(4).Park(root, find, pat.Essential, TimeSpan.FromSeconds(5), CancellationToken.None)!;
            var fromSingle = single.Park(root, find, pat.Essential, TimeSpan.FromSeconds(5), CancellationToken.None)!;
            CheckParked(root, find, pat.Essential, fromReused);
            Must(SameParked(fromReused, fromFresh), "reused instance differs from fresh instance");
            Must(SameParked(fromReused, fromSingle), "4-thread result differs from 1-thread result");
            comparedFresh++;
        }

        cancelReturnMs.Sort();
        var med = cancelReturnMs.Count > 0 ? cancelReturnMs[cancelReturnMs.Count / 2] : 0;
        Note($"{cancelledCalls} cancelled calls ({partialValid} returned legal partial result, median return {med:F2} ms), {comparedFresh} fresh/thread comparisons exact");
        Must(comparedFresh >= 5 && med < 10.0, "cancel and reuse checks");
    }

    private static bool SameParked(ParkedTSpin a, ParkedTSpin b) =>
        a.Find == b.Find && a.Essential == b.Essential && a.LaterFree == b.LaterFree && a.Reasons == b.Reasons
        && SameExact(a.After, b.After) && a.Next.Kind == b.Next.Kind
        && a.Next.ConcreteFind == b.Next.ConcreteFind && a.Next.Slot == b.Next.Slot;

    private sealed class PatternList : ITSpinPatternSink
    {
        public readonly List<TSpinPattern> Items = [];
        public void Found(ReadOnlySpan<TSpinPattern> patterns) => Items.AddRange(patterns);
        public void Complete(int placements) { }
    }

    private static List<TSpinRoot> LoadOrDefaultRoots(string? starts)
    {
        var list = new List<TSpinRoot>();
        if (!string.IsNullOrWhiteSpace(starts) && File.Exists(starts))
        {
            foreach (var line in File.ReadLines(starts))
            {
                if (line.Length == 0 || line[0] == '#') continue;
                var f = line.Split('\t');
                // Support both states.tsv (6+ columns, id at 0) and a1_rule_cases.tsv (position starts at column 3).
                var offset = f.Length >= 9 && f[1].All(char.IsDigit) && f[4].Contains(',') ? 3 : 0;
                if (f.Length < offset + 6) continue;
                var rows = new ushort[40];
                var r = f[offset + 1].Split(',', StringSplitOptions.RemoveEmptyEntries);
                for (var y = 0; y < Math.Min(r.Length, 20); y++) rows[y] = ushort.Parse(r[y]);
                if (rows.Take(20).Any(v => v == 0x3FF)) continue;
                var next = string.IsNullOrWhiteSpace(f[offset + 5]) ? [] : f[offset + 5].Split(',').Select(byte.Parse).ToArray();
                list.Add(new TSpinRoot(rows, byte.Parse(f[offset + 2]), byte.Parse(f[offset + 3]), f[offset + 4] != "0", true, next));
                if (list.Count >= 40) break;
            }
        }
        if (list.Count > 0) return list;

        // Built-in real mid-game boards (from benchmarks/tspin_audit/core/a1_rule_cases.tsv) + synthetic setups.
        list.Add(new TSpinRoot(MakeRows(1019, 1019, 1019, 1019, 1019, 1019, 1015, 1015, 999, 1015, 995, 967, 967, 771, 768, 768), 5, 0, false, true, [2, 2, 3, 5, 0]));
        list.Add(new TSpinRoot(MakeRows(911, 1019, 897, 515, 2), 5, 7, false, true, [2, 4, 6, 1, 5]));
        list.Add(new TSpinRoot(MakeRows(1015, 1015, 1015, 1015, 1015, 1015, 1007, 995, 995, 577), 3, 0, false, true, [5, 0, 3, 4, 1]));
        list.Add(new TSpinRoot(MakeRows(767, 1015, 1015, 1015, 1015, 995, 999, 967, 864, 512), 4, 5, false, true, [2, 0, 3, 0, 1]));
        list.Add(new TSpinRoot(MakeRows(1019, 1019, 1019, 1019, 1019, 1015, 1015, 1015, 1015, 1015, 1015, 1007, 1015, 1015, 1017, 767, 247, 167, 131), 5, 1, true, true, [5, 4, 3, 6, 0]));
        list.Add(new TSpinRoot(MakeRows(511, 511, 959, 959, 959, 1021, 1021, 1021, 1021, 959, 959, 959, 959, 1021, 1021, 1015, 992, 752, 528), 5, 6, false, true, [2, 0, 1, 4, 6]));
        list.Add(new TSpinRoot(MakeRows(1021, 1016, 767, 127, 128), 3, 7, false, true, [4, 5, 1, 2, 5]));
        list.Add(new TSpinRoot(MakeRows(767, 127, 128), 4, 0, false, true, [6, 5, 3, 1, 5]));
        return list;
    }
}
