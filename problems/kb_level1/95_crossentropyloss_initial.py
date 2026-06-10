import torch
import torch.nn.functional
import math

def run(predictions, targets):
    return torch.nn.functional.cross_entropy(predictions, targets)