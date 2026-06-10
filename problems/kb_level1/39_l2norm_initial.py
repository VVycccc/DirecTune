import torch
import torch.nn.functional
import math

def run(x):
    return x / torch.norm(x, p=2, dim=1, keepdim=True)