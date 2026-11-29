import torch

def get_params(*args):
    params = []
    for arg in args:
        params += list(arg.parameters())
    return params
