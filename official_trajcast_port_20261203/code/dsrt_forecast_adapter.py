"""Expose the preserved DSRT model through the official TrajCast Forecast interface.

This is an interface adapter only: DSRT still produces its own physical
displacements and endpoint velocities.  The adapter adds the two attributes the
official rollout engine expects (`rms_targets`, `edge_cutoff`) and writes the
normalized target vector into `AtomicGraph.target`.
"""

import torch
from torch import nn


class DSRTForecastAdapter(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("rms_targets", model.rms_targets.detach().clone())
        self.register_buffer(
            "edge_cutoff", torch.tensor(float(model.cfg.cutoff_angstrom))
        )

    def forward(self, data):
        output = self.model(data)
        data.target = output["target"]
        return data
