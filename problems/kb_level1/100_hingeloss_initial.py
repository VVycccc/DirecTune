import torch
import torch.nn.functional
import math

def run(predictions, targets):
    return torch.mean(torch.clamp(1 - predictions * targets, min=0))