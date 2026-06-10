import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.batch_norm(x, torch.zeros(64), torch.ones(64), torch.ones(64), torch.zeros(64), training=False, eps=1e-5)