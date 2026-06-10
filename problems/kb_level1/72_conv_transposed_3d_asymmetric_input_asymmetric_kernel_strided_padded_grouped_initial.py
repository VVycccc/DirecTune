import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.conv_transpose3d(x, torch.randn([32, 8, 3, 5, 7]), torch.zeros(32), stride=(2, 2, 2), padding=(1, 2, 3), dilation=1, groups=4)