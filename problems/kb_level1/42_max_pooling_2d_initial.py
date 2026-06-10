import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.max_pool2d(x, kernel_size=4, stride=1, padding=1, dilation=1)