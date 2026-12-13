"""Fast fixed-width extxyz position reader for the rollout writer.

The rollout writer emits one count line, one comment line and N atom lines of
constant byte width.  Positions are the first three numeric fields after the
species token.  This reader strips the species token with a regex and parses
all numeric fields at C speed, avoiding ASE's per-atom Python objects.

It validates the fixed-width assumption on every frame and raises on
mismatch; callers can fall back to ASE.
"""

import re

import numpy as np

SPECIES = re.compile(rb"(?m)^[A-Za-z]+")


def read_positions(path, stride=1, max_frames=0):
    positions = []
    with open(path, "rb") as f:
        index = 0
        line_width = None
        while True:
            count_line = f.readline()
            if not count_line:
                break
            n_atoms = int(count_line)
            if not f.readline():
                raise ValueError("truncated comment line")
            first = f.readline()
            if line_width is None:
                line_width = len(first)
            if len(first) != line_width:
                raise ValueError("non-constant atom line width")
            block = first + f.read((n_atoms - 1) * line_width)
            if len(block) != n_atoms * line_width:
                raise ValueError("truncated frame")
            if block.count(b"\n") != n_atoms or not block.endswith(b"\n"):
                raise ValueError("fixed-width frame validation failed")
            if index % stride == 0:
                clean = SPECIES.sub(b"", block)
                values = np.fromstring(clean, sep=" ")
                if values.size != n_atoms * 12:
                    raise ValueError(
                        f"expected {n_atoms * 12} numeric fields, got {values.size}")
                positions.append(values.reshape(n_atoms, 12)[:, :3].copy())
            index += 1
            if max_frames and index >= max_frames:
                break
    return np.asarray(positions, dtype=np.float64)
