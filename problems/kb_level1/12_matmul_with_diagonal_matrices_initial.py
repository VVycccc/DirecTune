import torch
import torch.nn.functional
import math

def run(A, B):
    return A.unsqueeze(1) * B