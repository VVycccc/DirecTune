import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.leaky_relu(x, negative_slope=negative_slope)