import torch
import torch.nn.functional
import math

def run(x):
    return torch.mean(x, dim=1)