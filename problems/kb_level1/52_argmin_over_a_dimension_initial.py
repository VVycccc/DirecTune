import torch
import torch.nn.functional
import math

def run(x):
    return torch.argmin(x, dim=1)