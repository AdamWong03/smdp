"""Compare rollout VDOS to the self-generated SPC/Fw NVE reference with the
same AML-style estimator.  The reference is 277 K and is used only as a
qualified physical reference, never as official-data supervision."""
import json, sys
from pathlib import Path
import ase.io, h5py, numpy as np

sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from physics.metrics import reference_vdos, spectral_overlap

REF = Path("/data1/wyd/research/foundation_mlip_adaptation/data/smdp_reference_md_v1/water/raw_nve/test_05/trajectory.h5")
OUT = Path("results/vdos_comparison.json")

def read_vel(path, skip=200):
    values = []
    for i, atoms in enumerate(ase.io.iread(str(path), index=":", format="extxyz")):
        if i >= skip:
            values.append(atoms.arrays["velocities"].copy())
    return np.asarray(values, dtype=np.float64), np.asarray(atoms.get_atomic_numbers())

with h5py.File(REF, "r") as handle:
    ref_v = handle["velocities_A_per_fs"][::10][:10000].astype(np.float64)
    ref_z = handle["atomic_numbers"][:]
reference = {}
for name, mask in [("H", ref_z == 1), ("O", ref_z == 8)]:
    reference[name] = reference_vdos(ref_v[:, mask], 5.0)

result = {"reference": "self-generated SPC/Fw NVE test_05, 277 K, 5 fs, 50 ps",
          "estimator": "AML-style reference_vdos", "rollouts": {}}
for label, path in [("published_nvt_10ps", "results/published_nvt_10ps/trajectory.extxyz"),
                    ("published_nve_10ps", "results/published_nve_10ps/trajectory.extxyz"),
                    ("dsrt_nvt_10ps", "results/dsrt_nvt_10ps/trajectory.extxyz"),
                    ("dsrt_nve_10ps", "results/dsrt_nve_10ps/trajectory.extxyz")]:
    velocities, numbers = read_vel(path)
    entry = {}
    for name, mask in [("H", numbers == 1), ("O", numbers == 8)]:
        frequency, intensity = reference_vdos(velocities[:, mask], 5.0)
        ref_f, ref_i = reference[name]
        interp = np.interp(ref_f, frequency, intensity)
        overlap = spectral_overlap(ref_f, ref_i, interp)
        band = (ref_f > 1) & (ref_f < 100)
        entry[name] = {
            "peak_thz": float(frequency[(frequency > 1) & (frequency < 100)][
                np.argmax(intensity[(frequency > 1) & (frequency < 100)])]),
            "reference_peak_thz": float(ref_f[band][np.argmax(ref_i[band])]),
            "spectral_overlap": float(overlap),
            "frequency_thz": frequency.tolist(),
            "intensity": intensity.tolist(),
        }
    result["rollouts"][label] = entry
OUT.write_text(json.dumps(result) + "\n")
print(json.dumps({k: {s: {kk: round(vv, 3) for kk, vv in v.items()
                          if isinstance(vv, float)} for s, v in entry.items()}
                  for k, entry in result["rollouts"].items()}, indent=2))
