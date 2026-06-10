import torch
import torch.nn.functional
import math

def run(x):
    return torch.cumprod(x, dim=1)