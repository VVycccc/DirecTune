import torch
import torch.nn.functional
import math

def run(predictions, targets):
    return torch.nn.functional.smooth_l1_loss(predictions, targets)