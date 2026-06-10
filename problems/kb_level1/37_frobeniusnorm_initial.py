import torch
import torch.nn.functional
import math

def run(x):
    norm = torch.norm(x, p='fro')
    return x / norm