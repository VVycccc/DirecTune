import torch
import torch.nn.functional
import math

def run(x):
    return torch.sum(x, dim=1, keepdim=True)