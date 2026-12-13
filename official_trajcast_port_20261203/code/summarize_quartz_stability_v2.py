import glob
import json
import re


def collect(pattern):
    rows = {}
    for path in glob.glob(pattern):
        match = re.search(r"val(\d+)_1ns", path)
        if not match:
            continue
        rows[int(match.group(1))] = json.load(open(path))
    return rows


def summ(rows):
    if not rows:
        return "none"
    rots = [d["max_tetrahedral_rotation_deg"] for d in rows.values()]
    ss = [d["min_structure_factor_Si"] for d in rows.values()]
    pers = [d["min_neighbor_persistence"] for d in rows.values()]
    msd = [d["internal_msd"]["msd_end_A2"] for d in rows.values()]
    comv = [d["max_com_velocity_A_per_fs"] for d in rows.values()]
    npass = sum(1 for d in rows.values()
                if d["max_tetrahedral_rotation_deg"] < 30
                and d["min_structure_factor_Si"] > 0.2
                and d["min_neighbor_persistence"] > 0.99)
    return (f"n={len(rows)} stable={npass} rot {min(rots):.1f}-{max(rots):.1f} "
            f"S {min(ss):.3f}-{max(ss):.3f} pers {min(pers):.2f} "
            f"msd {min(msd):.3f}-{max(msd):.3f} comv {max(comv):.1e}")


for name, pattern in [
        ("origA", "results/quartz_v2_A_val*_1ns/stability_v2.json"),
        ("origB", "results/quartz_v2_B_val*_1ns/stability_v2.json"),
        ("origC", "results/quartz_v2_C_val*_1ns/stability_v2.json"),
        ("indA", "results/quartz_independent_A_val*_1ns/stability_v2.json"),
        ("indB", "results/quartz_independent_B_val*_1ns/stability_v2.json"),
        ("indC", "results/quartz_independent_C_val*_1ns/stability_v2.json")]:
    print(name, summ(collect(pattern)))
