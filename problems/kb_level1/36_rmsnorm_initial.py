import torch
import torch.nn.functional
import math

def run(x):
    rms = torch.sqrt(torch.mean(x ** 2, dim=1, keepdim=True) + self.eps)
    return x / rms