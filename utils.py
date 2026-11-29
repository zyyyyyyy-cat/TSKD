"""Utilities shared by WHU-MARS TSKD training and tests."""

from __future__ import absolute_import, print_function

import copy
import os
import random
import sys
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data.sampler import Sampler


def set_seed(seed, cuda=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = 0.0
        self.count = 0

    def update(self, value, n=1):
        self.val = float(value)
        self.sum += float(value) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


class Logger(object):
    def __init__(self, path=None):
        self.console = sys.stdout
        self.file = None
        if path:
            directory = os.path.dirname(path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            self.file = open(path, "a", encoding="utf-8")

    def write(self, message):
        self.console.write(message)
        if self.file is not None:
            self.file.write(message)

    def flush(self):
        self.console.flush()
        if self.file is not None:
            self.file.flush()

    def close(self):
        if self.file is not None:
            self.file.close()


class PKMSampler(Sampler):
    """UAD-style P x M x K identity-balanced sampler.

    ``batch_size`` is P*K for one modality.  Each yielded element is a tuple
    ``(rgb_index, nir_index, tir_index)`` and the dataset returns three images,
    so the physical number of images is ``batch_size * M``.
    """

    def __init__(self, data_source, batch_size, num_instances, modalities):
        self.data_source = data_source
        self.batch_size = int(batch_size)
        self.num_instances = int(num_instances)
        self.modalities = tuple(modalities)
        if self.batch_size <= 0 or self.num_instances <= 0:
            raise ValueError("batch_size and num_instances must be positive")
        if self.batch_size % self.num_instances:
            raise ValueError("batch_size must be divisible by num_instances")
        self.num_pids_per_batch = self.batch_size // self.num_instances

        self.index_dic = defaultdict(lambda: defaultdict(list))
        for modality in self.modalities:
            if modality not in data_source:
                raise KeyError("Missing modality in training data: {}".format(modality))
            for index, (_, pid, _, _) in enumerate(data_source[modality]):
                self.index_dic[pid][modality].append(index)
        self.pids = sorted(self.index_dic)
        if len(self.pids) < self.num_pids_per_batch:
            raise ValueError("Not enough identities for one P x M x K batch")

        self.pid_sample_count = {}
        self.length = 0
        for pid in self.pids:
            counts = [len(self.index_dic[pid][m]) for m in self.modalities]
            if any(count == 0 for count in counts):
                raise ValueError("Identity {} is absent from at least one modality".format(pid))
            needed = max(max(counts), self.num_instances)
            needed = needed - needed % self.num_instances
            self.pid_sample_count[pid] = needed
            self.length += needed

    @staticmethod
    def _sample_to_length(indices, length):
        indices = list(indices)
        if len(indices) >= length:
            result = np.random.choice(indices, size=length, replace=False).tolist()
        else:
            repeats, remainder = divmod(length, len(indices))
            result = indices * repeats
            if remainder:
                result.extend(random.sample(indices, remainder))
        random.shuffle(result)
        return result

    def __iter__(self):
        groups = defaultdict(lambda: defaultdict(list))
        for pid in self.pids:
            needed = self.pid_sample_count[pid]
            for modality in self.modalities:
                sampled = self._sample_to_length(self.index_dic[pid][modality], needed)
                groups[pid][modality] = [
                    sampled[i:i + self.num_instances]
                    for i in range(0, needed, self.num_instances)
                ]

        available = copy.deepcopy(self.pids)
        final_indices = []
        while len(available) >= self.num_pids_per_batch:
            selected = random.sample(available, self.num_pids_per_batch)
            for pid in selected:
                modality_groups = [groups[pid][m].pop(0) for m in self.modalities]
                final_indices.extend(zip(*modality_groups))
                if not groups[pid][self.modalities[0]]:
                    available.remove(pid)
        return iter(final_indices)

    def __len__(self):
        return self.length
