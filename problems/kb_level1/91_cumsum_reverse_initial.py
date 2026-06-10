import torch
import torch.nn.functional
import math

def run(x):
    return torch.cumsum(x.flip(1), dim=1).flip(1)