import torch
import torch.nn.functional
import math

def run(A, B):
    return torch.einsum('bijl,lk->bijk', A, B)