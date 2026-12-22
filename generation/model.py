"""Latent packing helpers for the retained 64 x 16 representation."""
import torch


def flatten(z):
    return torch.cat((z[:, :, 0].mean(1, keepdim=True), z[:, :, 1:].flatten(1)), 1)


def unpack(x):
    return torch.cat((x[:, :1, None].expand(-1, 64, 1), x[:, 1:].reshape(-1, 64, 15)), 2)
