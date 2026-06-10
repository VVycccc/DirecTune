import torch
import torch.nn.functional
import math

def run(x):
    return x / (1 + torch.abs(x))