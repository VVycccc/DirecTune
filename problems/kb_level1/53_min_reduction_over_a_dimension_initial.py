import torch
import torch.nn.functional
import math

def run(x):
    return torch.min(x, dim=1)[0]