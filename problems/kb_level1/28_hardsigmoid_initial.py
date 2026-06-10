import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.hardsigmoid(x)