"""Concatenate extxyz frames by explicit bounds (text copy, no reserialization)."""

import argparse
from pathlib import Path


def copy_part(out, path, start, end):
    wrote = 0
    with open(path, "r") as handle:
        frame = 0
        while True:
            first = handle.readline()
            if not first:
                break
            try:
                n_atoms = int(first.strip())
            except ValueError:
                raise ValueError(f"bad frame header in {path}: {first!r}")
            header = handle.readline()
            atoms = [handle.readline() for _ in range(n_atoms)]
            if not atoms[-1]:
                raise ValueError(f"truncated frame in {path}")
            if frame < start:
                frame += 1
                continue
            if end is not None and frame > end:
                break
            out.write(first)
            out.write(header)
            out.writelines(atoms)
            wrote += 1
            frame += 1
    return wrote


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--atoms", type=int, required=True)
    p.add_argument("--part", action="append", required=True,
                   help="path:start:end (end may be empty)")
    args = p.parse_args()
    total = 0
    with open(args.output, "w") as out:
        for spec in args.part:
            fields = spec.rsplit(":", 2)
            path, start, end = fields[0], int(fields[1]), fields[2]
            end = int(end) if end else None
            total += copy_part(out, path, start, end)
    print(total)


if __name__ == "__main__":
    main()
