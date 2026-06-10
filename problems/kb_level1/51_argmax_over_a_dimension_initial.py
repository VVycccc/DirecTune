import torch
import torch.nn.functional
import math

def run(x):
    return torch.argmax(x, dim=1)