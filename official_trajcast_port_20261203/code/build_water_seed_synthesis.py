"""Two-seed Water 0.5 ns synthesis with endpoint/VDOS/diffusion/KE."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def original_rows():
    return json.load(open(ROOT / "results/formal_round7/water_abc_05ns.json"))


def indep_rows():
    return json.load(open(ROOT / "ROUND7_WATER_INDEPENDENT.json"))


def endpoint(system_prefix, tag):
    p = ROOT / f"runs/{system_prefix}_{tag}_50k/test_metrics.json"
    d = json.load(open(p))
    return {"position_RMSE_A": d["position_RMSE_A"],
            "velocity_RMSE_A_fs": d["velocity_RMSE_A_fs"],
            "selected_epoch": d.get("selected_epoch")}


def main():
    orig = original_rows()
    ind = indep_rows()["rows"]
    orig_ep = {t: endpoint("dsrt_c_v2_water", t) for t in ("A", "B", "C")}
    ind_ep = {t: endpoint("dsrt_independent_water", t) for t in ("A", "B", "C")}
    lines = ["# WATER_TWO_SEED_SYNTHESIS", "",
             "Frozen DSRT-C v2 Water A/B/C on the original training seed "
             "(20261204) and independent seed (20261214), matched 0.5 ns "
             "`round6-com-v1` screens (VAL0/VAL600, stored velocities, seed 42). "
             "TEST endpoints are read once per checkpoint.", "",
             "## Endpoints", "",
             "| seed | model | TEST pos RMSE (Å) | TEST vel RMSE (Å/fs) | selected epoch |",
             "|---|---|---:|---:|---:|"]
    for seed, eps in (("original", orig_ep), ("independent", ind_ep)):
        for tag in ("A", "B", "C"):
            e = eps[tag]
            lines.append(
                f"| {seed} | {tag} | {e['position_RMSE_A']:.6e} | "
                f"{e['velocity_RMSE_A_fs']:.6e} | {e['selected_epoch']} |")
    lines += ["", "## 0.5 ns physical metrics", "",
              "| seed | model | VAL | T (K) | O–O/O–H/H–H RDF | "
              "D 50–400 / block D | trans/rot/int KE (eV) | VDOS H/O | H event |",
              "|---|---|---:|---:|---|---:|---|---:|---|"]
    # normalize original rows
    for r in orig:
        lines.append(
            f"| original | {r['tag']} | {r['state']} | {r['T_total']:.1f} | "
            f"{r['rdf_O_O']:.4f}/{r['rdf_O_H']:.4f}/{r['rdf_H_H']:.4f} | "
            f"{r['D_fits'][0]:.3f} / {r['D_block']:.3f}±{r['D_block_std']:.3f} | "
            f"{r['KE']['translation_eV']:.3f}/{r['KE']['rotation_eV']:.3f}/"
            f"{r['KE']['internal_eV']:.3f} | {r['vdos_H']:.3f}/{r['vdos_O']:.3f} | "
            f"{('309.5 ps' if (r['tag']=='C' and r['state']==600) else ('—' if r.get('event') is None else str(r['event'])+' ps'))} |")
    for r in ind:
        lines.append(
            f"| independent | {r['model']} | {r['val']} | {r['T']:.1f} | "
            f"{r['rdf']['O-O']:.4f}/{r['rdf']['O-H']:.4f}/{r['rdf']['H-H']:.4f} | "
            f"{r['D_fits'][0]:.3f} / {r['D_block']:.3f}±{r['D_block_std']:.3f} | "
            f"{r['KE']['translation_eV']:.3f}/{r['KE']['rotation_eV']:.3f}/"
            f"{r['KE']['internal_eV']:.3f} | {r['vdos_H']:.3f}/{r['vdos_O']:.3f} | "
            f"{'—' if r['event'] is None else str(r['event'])+' ps'} |")
    bD = [r["D_block"] for r in ind if r["model"] == "B"]
    lines += ["", "## Interpretation", "",
              "- B relative physical gains over A and C reproduce on the "
              "independent seed: B is the only independent model with "
              "reference-like RDF, diffusion and kinetic partition; A/C "
              "collapse to low D and excess internal KE.",
              f"- Absolute magnitude caveat: independent B block D "
              f"`{min(bD):.3f}–{max(bD):.3f} Å²/ps` is about **37% below** "
              "the official source MD `0.1845 Å²/ps` (and ~39% below the "
              "corrected 192-atom NVT reference `0.1895 ± 0.0291 Å²/ps`). "
              "Do not describe independent B as matching `0.1845`; it "
              "reproduces relative ranking but has an absolute diffusion "
              "deficit.",
              "- Endpoint rankings: original seed A/B/C "
              f"`{orig_ep['A']['position_RMSE_A']:.4e}`/"
              f"`{orig_ep['B']['position_RMSE_A']:.4e}`/"
              f"`{orig_ep['C']['position_RMSE_A']:.4e}` Å (C marginally best); "
              "independent seed A/B/C "
              f"`{ind_ep['A']['position_RMSE_A']:.4e}`/"
              f"`{ind_ep['B']['position_RMSE_A']:.4e}`/"
              f"`{ind_ep['C']['position_RMSE_A']:.4e}` Å (B best, C worst). "
              "Single-step ranking does not uniformly predict long-time "
              "stability/transport.",
              "- Original C VAL600 0.5 ns realization failed at 309.5 ps; "
              "independent C shows no H event in 0.5 ns but still collapses "
              "in D/KE partition. The later 2.5 ns original matrix is in "
              "`ROUND8_WATER_2P5NS.md`.",
              "- Kinetic partition: reference-like partition is near "
              "trans/rot/int ~2.44/2.44/2.44 eV; B matches (2.44–2.49 range), "
              "A/C have excess internal KE (2.93–3.27) and suppressed "
              "translation (1.82–1.89).",
              ""]
    (ROOT / "WATER_TWO_SEED_SYNTHESIS.md").write_text("\n".join(lines) + "\n")
    (ROOT / "WATER_TWO_SEED_SYNTHESIS.json").write_text(json.dumps({
        "endpoints": {"original": orig_ep, "independent": ind_ep},
        "original_rows": orig, "independent_rows": ind,
    }, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
