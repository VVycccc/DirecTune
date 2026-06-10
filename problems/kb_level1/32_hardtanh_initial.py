import torch
import torch.nn.functional
import math

def run(x):
    return F.hardtanh(x, min_val=-1.0, max_val=1.0)