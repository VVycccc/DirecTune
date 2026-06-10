import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.avg_pool2d(x, kernel_size=11, stride=1, padding=0, dilation=1)