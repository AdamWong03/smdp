"""Write the first N frames (or a frame range) of an extxyz trajectory.

Usage: round11_trim_extxyz.py --input IN --output OUT --max-frames N
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-frames", type=int, required=True)
    ap.add_argument("--start-frame", type=int, default=0)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    copied = 0
    seen = 0
    with open(args.input) as fi, open(args.output, "w") as fo:
        while True:
            head = fi.readline()
            if not head:
                break
            if not head.strip():
                continue
            n = int(head)
            comment = fi.readline()
            body = [fi.readline() for _ in range(n)]
            if seen >= args.start_frame and copied < args.max_frames:
                fo.write(head)
                fo.write(comment)
                fo.writelines(body)
                copied += 1
            seen += 1
            if copied >= args.max_frames:
                break
    print(f"wrote {copied} frames (read {seen}) to {args.output}")


if __name__ == "__main__":
    main()
