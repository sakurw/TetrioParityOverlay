"""Piece geometry, SRS+ kicks and T-spin upgrade offsets (y up, box origin = lower-left, spawn (3, 20)).

Same data as src/TetrioParity.Core/Gameplay (TetrominoGeometry, RotationRules, SpinRules) with the corrected
SRS+ I rows (L->0, L->2). check_against_core() parses the C# sources and raises if they differ.
Piece order I J L O S T Z = 0..6, rotation 0 spawn, 1 right (CW), 2 reverse, 3 left.
"""
import os
import re

PIECES = "IJLOSTZ"
SPAWN = {
    "I": [(0, 2), (1, 2), (2, 2), (3, 2)], "J": [(0, 2), (0, 1), (1, 1), (2, 1)], "L": [(2, 2), (0, 1), (1, 1), (2, 1)],
    "O": [(1, 2), (2, 2), (1, 1), (2, 1)], "S": [(1, 2), (2, 2), (0, 1), (1, 1)], "T": [(1, 2), (0, 1), (1, 1), (2, 1)],
    "Z": [(0, 2), (1, 2), (1, 1), (2, 1)],
}
JLSTZ_KICKS = {
    (0, 1): [(-1, 0), (-1, 1), (0, -2), (-1, -2)], (1, 0): [(1, 0), (1, -1), (0, 2), (1, 2)],
    (1, 2): [(1, 0), (1, -1), (0, 2), (1, 2)], (2, 1): [(-1, 0), (-1, 1), (0, -2), (-1, -2)],
    (2, 3): [(1, 0), (1, 1), (0, -2), (1, -2)], (3, 2): [(-1, 0), (-1, -1), (0, 2), (-1, 2)],
    (3, 0): [(-1, 0), (-1, -1), (0, 2), (-1, 2)], (0, 3): [(1, 0), (1, 1), (0, -2), (1, -2)],
    (0, 2): [(0, 1), (1, 1), (-1, 1), (1, 0), (-1, 0)], (1, 3): [(1, 0), (1, 2), (1, 1), (0, 2), (0, 1)],
    (2, 0): [(0, -1), (-1, -1), (1, -1), (-1, 0), (1, 0)], (3, 1): [(-1, 0), (-1, 2), (-1, 1), (0, 2), (0, 1)],
}
I_KICKS = {
    (0, 1): [(1, 0), (-2, 0), (-2, -1), (1, 2)], (1, 0): [(-1, 0), (2, 0), (-1, -2), (2, 1)],
    (1, 2): [(-1, 0), (2, 0), (-1, 2), (2, -1)], (2, 1): [(-2, 0), (1, 0), (-2, 1), (1, -2)],
    (2, 3): [(2, 0), (-1, 0), (2, 1), (-1, -2)], (3, 2): [(1, 0), (-2, 0), (1, 2), (-2, -1)],
    (3, 0): [(1, 0), (-2, 0), (1, -2), (-2, 1)], (0, 3): [(-1, 0), (2, 0), (2, -1), (-1, 2)],
    (0, 2): [(0, 1)], (1, 3): [(1, 0)], (2, 0): [(0, -1)], (3, 1): [(-1, 0)],
}
# the kick with direct-excluded index 3 upgrades Mini to Full when its offset is this one
UPGRADE = {
    (0, 1): (-1, -2), (1, 0): (1, 2), (1, 2): (1, 2), (2, 1): (-1, -2), (2, 3): (1, -2), (3, 2): (-1, 2),
    (3, 0): (-1, 2), (0, 3): (1, -2), (0, 2): (1, 0), (1, 3): (0, 2), (2, 0): (-1, 0), (3, 1): (0, 2),
}


def cells(p, r):
    """Local cells of piece index p in rotation r (O does not rotate)."""
    pts, size = SPAWN[PIECES[p]], 3 if PIECES[p] == "I" else 2
    for _ in range(0 if PIECES[p] == "O" else r):
        pts = [(y, size - x) for x, y in pts]
    return pts


def kicks(p, a, b):
    """Ordered tests including the direct one."""
    t = {"O": {}, "I": I_KICKS}.get(PIECES[p], JLSTZ_KICKS)
    return [(0, 0)] + t.get((a, b), [])


def check_against_core(root):
    d = os.path.join(root, "src", "TetrioParity.Core", "Gameplay")
    rot = {"Spawn": 0, "Right": 1, "Reverse": 2, "Left": 3}
    pair = re.compile(r"\((-?\d+), (-?\d+)\)")
    row = re.compile(r"\[new\(RotationState\.(\w+), RotationState\.(\w+)\)\] = (.*?),?\s*$", re.M)

    def block(text, name):
        s = text[text.index(name):]
        s = s[:s.index("};")]
        return {(rot[a], rot[b]): [(int(x), int(y)) for x, y in pair.findall(v)] for a, b, v in row.findall(s)}

    rules = open(os.path.join(d, "RotationRules.cs"), encoding="utf-8-sig").read()
    spins = open(os.path.join(d, "SpinRules.cs"), encoding="utf-8-sig").read()
    geo = open(os.path.join(d, "TetrominoGeometry.cs"), encoding="utf-8-sig").read()
    shapes = {m[0]: [(int(x), int(y)) for x, y in pair.findall(m[1])]
              for m in re.findall(r"\[CellKind\.(\w)\] = \[(.*?)\],\s*$", geo, re.M)}
    if block(rules, "> Jlstz =") != JLSTZ_KICKS:
        raise ValueError("JLSTZ kicks differ from Core")
    if block(rules, "> SrsPlusI =") != I_KICKS:
        raise ValueError("I kicks differ from Core")
    if {k: v[0] for k, v in block(spins, "> UpgradeOffsets =").items()} != UPGRADE:
        raise ValueError("upgrade offsets differ from Core")
    if shapes != SPAWN:
        raise ValueError("spawn shapes differ from Core")
