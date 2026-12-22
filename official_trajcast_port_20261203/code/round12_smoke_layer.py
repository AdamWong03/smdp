import sys, torch
sys.path.insert(0, "code")
import round12_common as C
import round12_precision as PR
C.initialize_standard_flags()
gs = PR.get_graphs([0, 1], torch.float64)
for dtype in ["fp64", "fp32"]:
    m, p, c = C.load_official_model(device="cpu", dtype=dtype)
    cap = PR.run_layerwise_one(m, "official", gs, "cpu", dtype)
    print("official", dtype, "layers", list(cap.keys()), {k: v.shape for k, v in cap.items()})
