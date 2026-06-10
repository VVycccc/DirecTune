import torch
import torch.nn.functional
import math

def run(x, mask):
    return torch.cumsum(x * mask, dim=1)