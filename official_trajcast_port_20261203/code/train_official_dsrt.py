"""Compatibility launcher for the preserved Lightweight DSRT trainer on the
official TrajCast Water cache.  Only environment/import shims live here; the
model and training objective are the preserved implementations."""

import sys

import torch

torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load


def _load_with_pickle(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIGINAL_LOAD(*args, **kwargs)


torch.load = _load_with_pickle

sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")

import train_relational  # noqa: E402


if __name__ == "__main__":
    train_relational.main()
