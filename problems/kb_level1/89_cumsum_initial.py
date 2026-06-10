import torch
import torch.nn.functional
import math

def run(x):
    return torch.cumsum(x, dim=1)