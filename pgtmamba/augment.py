"""The six SleePyCo augmentations, in their original order and RNG streams.

Derived from GIST-AILAB/SleePyCo (MIT); see THIRD_PARTY_NOTICES.md.
Applied independently to each epoch, twice, only during SupCon training.
"""
import random
import numpy as np
import torch
from scipy import signal
from scipy.ndimage import shift


def augment_epoch(x):
    if torch.rand(1) < .5:
        x = x * random.uniform(.5, 2.0)
    if torch.rand(1) < .5:
        offset = random.randint(-300, 300)
        x = shift(input=x[0], shift=offset, mode="constant", cval=0.0)[None, :]
    if torch.rand(1) < .5:
        x = x + random.uniform(-10.0, 10.0)
    if torch.rand(1) < .5:
        length = random.randint(0, 300)
        start = random.randint(0, x.shape[1] - length)
        mask = np.concatenate([np.ones((1, start)), np.zeros((1, length)),
                               np.ones((1, x.shape[1] - length - start))], axis=1)
        x = x * mask
    if torch.rand(1) < .5:
        sigma = random.uniform(0.0, .2)
        x = x + np.random.normal(0, sigma, x.shape)
    if torch.rand(1) < .5:
        center = random.uniform(.5, 30.0) + 1.0
        b, a = signal.iirnotch(center, center / 2.0, fs=100.0)
        x = signal.lfilter(b, a, x)
    return x


def augment_sequence(x):
    return np.stack([augment_epoch(x[i:i + 1])[0] for i in range(len(x))], axis=0)
