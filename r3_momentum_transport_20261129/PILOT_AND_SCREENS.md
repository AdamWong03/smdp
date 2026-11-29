# Pilot and physical screens

Status: **not run by design**.

The mechanism gate returned NO-GO. The supervisor's decision rule says:
"Proceed to the proposed architecture modification only if the combined
evidence supports a material momentum-transport defect" and "If the diagnosis
contradicts the hypothesis or indicates that position errors dominate, stop and
report the evidence."

The gate found no material local momentum-transport defect and found that
position/geometry replacement, not velocity replacement, restores the early
kinetic partition. Therefore:

- no antisymmetric edge-momentum implementation was written;
- no head-fitting stage was run;
- no 25k-update pilot or equal-budget control was run;
- no pilot learning curves exist;
- no 20 ps NVE or 100 ps NVT candidate screens were run;
- no 100 ps NVE, 2.5 ns NVT, 15 ns NVT, or 250k formal training was run;
- no Quartz generalization run was started.

The operational criteria (≥50% reduction in aggregate relative
kinetic-partition error, recovery of translation/rotation without internal
overheating, no worse NVE drift, no RDF/VDOS deterioration, no numerical
failure) are **not evaluated and not claimed**.

Running a pilot would test a mechanism the frozen-model evidence does not
support. The next round, if any, should target the position/geometry
accumulation identified in `MOMENTUM_TRANSPORT_DIAGNOSIS.md` before introducing
another architecture.
