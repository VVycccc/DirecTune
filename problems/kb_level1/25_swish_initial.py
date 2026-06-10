import torch
import torch.nn.functional
import math

def run(x):
    return x * torch.sigmoid(x)