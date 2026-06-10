import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.conv_transpose2d(x, torch.randn([32, 16, 3, 5]), torch.zeros(64), stride=(2, 3), padding=(1, 2), dilation=(2, 1), groups=4)