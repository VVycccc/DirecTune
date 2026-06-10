import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.layer_norm(x, [64, 256, 256], torch.ones(*[64, 256, 256]), torch.zeros(*[64, 256, 256]), eps=1e-5)