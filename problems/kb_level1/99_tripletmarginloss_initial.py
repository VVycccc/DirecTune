import torch
import torch.nn.functional
import math

def run(anchor, positive, negative):
    return loss_fn(anchor, positive, negative)