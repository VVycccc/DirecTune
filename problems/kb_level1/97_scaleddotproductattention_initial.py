import torch
import torch.nn.functional
import math

def run(Q, K, V):
    out = torch.nn.functional.scaled_dot_product_attention(Q, K, V)
    return out