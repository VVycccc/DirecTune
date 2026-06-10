import torch
import torch.nn.functional
import math

def run(x):
    return x / torch.mean(torch.abs(x), dim=1, keepdim=True)