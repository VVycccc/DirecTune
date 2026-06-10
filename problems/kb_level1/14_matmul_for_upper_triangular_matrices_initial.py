import torch
import torch.nn.functional
import math

def run(A, B):
    return torch.triu(torch.matmul(A, B))