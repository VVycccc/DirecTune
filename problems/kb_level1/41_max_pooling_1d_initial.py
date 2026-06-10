import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.max_pool1d(x, kernel_size=8, stride=1, padding=4, dilation=3)