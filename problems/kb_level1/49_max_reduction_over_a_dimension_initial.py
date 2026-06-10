import torch
import torch.nn.functional
import math

def run(x):
    return torch.max(x, dim=1)[0]