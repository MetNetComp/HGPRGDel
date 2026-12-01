"""Baseline adapters (DNN, DeepGDel, NMA, GraphGDel) re-trained under the leave-out protocol.

Each baseline is trained from scratch on the same outer folds, with the same inner
validation split, as the HGPRGDel main model. Run from the repository root::

    python -m baseline.leaveout.run --method NMA --CBM e_coli_core
"""

from baseline.leaveout.base import BaselineAdapter, BaselineData, PairClassifierAdapter

__all__ = ["BaselineAdapter", "BaselineData", "PairClassifierAdapter"]
