import torch
import torch.nn.functional
import math

def run(x):
    return F.elu(x, alpha=alpha)