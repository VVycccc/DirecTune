import torch
import torch.nn.functional
import math

def run(predictions, targets):
    return torch.nn.functional.kl_div(torch.log(predictions), targets, reduction='batchmean')