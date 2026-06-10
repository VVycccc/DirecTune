import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.group_norm(x, 8, torch.ones(8), torch.zeros(8), eps=1e-5)