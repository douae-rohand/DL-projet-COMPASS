"""Graine aléatoire globale pour la reproductibilité des expériences COMPASS."""

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Fixe les graines aléatoires (random, numpy, torch) pour rendre les résultats reproductibles."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
