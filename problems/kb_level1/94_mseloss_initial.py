import torch
import torch.nn.functional
import math

def run(predictions, targets):
    return torch.mean((predictions - targets) ** 2)