import torch
import torch.nn.functional
import math

def run(x):
    return torch.log_softmax(x, dim=dim)