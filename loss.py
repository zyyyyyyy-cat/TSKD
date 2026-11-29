"""Losses used by T0/T1/T2 on WHU-MARS."""

from __future__ import absolute_import, print_function

import itertools

import torch
import torch.nn as nn
import torch.nn.functional as F


class OriTripletLoss(nn.Module):
    """Official TSKD joint batch-hard triplet loss."""

    def __init__(self, batch_size=None, margin=0.2):
        super(OriTripletLoss, self).__init__()
        self.margin = margin
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)

    def forward(self, inputs, targets):
        n = inputs.size(0)
        if n != targets.numel():
            raise ValueError("Triplet features and labels have different lengths")
        dist = torch.pow(inputs, 2).sum(dim=1, keepdim=True).expand(n, n)
        dist = dist + dist.t()
        dist.addmm_(inputs, inputs.t(), beta=1, alpha=-2)
        dist = dist.clamp(min=1e-12).sqrt()
        mask = targets.view(n, 1).eq(targets.view(1, n))
        if (~mask).sum(dim=1).min().item() == 0:
            raise ValueError("Joint batch-hard triplet requires at least two identities")
        dist_ap = torch.stack([dist[i][mask[i]].max() for i in range(n)])
        dist_an = torch.stack([dist[i][~mask[i]].min() for i in range(n)])
        target = torch.ones_like(dist_an)
        loss = self.ranking_loss(dist_an, dist_ap, target)
        correct = torch.ge(dist_an, dist_ap).sum().item()
        return loss, correct


class MMD_loss(nn.Module):
    """Five-scale adaptive RBF MMD from the released TSKD implementation."""

    def __init__(self, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        super(MMD_loss, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = fix_sigma

    def gaussian_kernel(self, source, target):
        if source.ndim != 2 or target.ndim != 2:
            raise ValueError("MMD inputs must be two-dimensional feature matrices")
        if source.size(0) != target.size(0) or source.size(0) == 0:
            raise ValueError("TSKD MMD requires equal, non-empty modality sets")
        total = torch.cat((source, target), dim=0)
        distances = (total.unsqueeze(0) - total.unsqueeze(1)).pow(2).sum(dim=2)
        sample_count = total.size(0)
        if self.fix_sigma is None:
            denominator = sample_count * sample_count - sample_count
            bandwidth = distances.detach().sum() / max(denominator, 1)
        else:
            bandwidth = distances.new_tensor(float(self.fix_sigma))
        bandwidth = bandwidth.clamp_min(1e-12)
        bandwidth = bandwidth / (self.kernel_mul ** (self.kernel_num // 2))
        return sum(
            torch.exp(-distances / (bandwidth * (self.kernel_mul ** i)))
            for i in range(self.kernel_num)
        )

    def forward(self, source, target):
        batch_size = source.size(0)
        kernels = self.gaussian_kernel(source, target)
        xx = kernels[:batch_size, :batch_size]
        yy = kernels[batch_size:, batch_size:]
        xy = kernels[:batch_size, batch_size:]
        yx = kernels[batch_size:, :batch_size]
        return torch.mean(xx + yy - xy - yx)


def identity_loss(logits, labels, confidences=None):
    """Ordinary CE or confidence-weighted SI with a fixed 3B denominator."""
    per_sample = F.cross_entropy(logits, labels, reduction="none")
    if confidences is None:
        return per_sample.mean()
    if confidences.shape != per_sample.shape:
        raise ValueError("SI confidences must align one-to-one with logits")
    return (per_sample * confidences).sum() / per_sample.numel()


def self_mimic_loss(features_by_modality, labels, confidences_by_modality,
                    prototypes):
    """Confidence-weighted modality-specific L1 to fixed prototypes."""
    if not prototypes.is_floating_point() or prototypes.requires_grad:
        raise ValueError("Prototypes must be fixed floating-point tensors")
    losses = []
    for modality_index, (features, confidences) in enumerate(
            zip(features_by_modality, confidences_by_modality)):
        targets = prototypes[modality_index].index_select(0, labels).detach()
        sample_l1 = torch.abs(features - targets).mean(dim=1)
        losses.append((sample_l1 * confidences).mean())
    return torch.stack(losses).sum()


def three_modality_md(features_by_modality, labels, mmd_loss=None):
    """Identity-conditioned RGB-NIR/RGB-TIR/NIR-TIR bidirectional MMD.

    Each direction detaches its target.  The six directional terms are summed,
    then divided by three modality pairs and by the number of batch identities,
    matching the implementation choice fixed in ``idea.md``.
    """
    if len(features_by_modality) != 3:
        raise ValueError("Three-modality MD requires RGB, NIR, and TIR features")
    mmd_loss = mmd_loss or MMD_loss()
    identities = torch.unique(labels, sorted=True)
    if identities.numel() == 0:
        return features_by_modality[0].sum() * 0.0
    total = features_by_modality[0].new_zeros(())
    for identity in identities:
        mask = labels.eq(identity)
        sets = [features[mask] for features in features_by_modality]
        counts = [features.size(0) for features in sets]
        if len(set(counts)) != 1 or counts[0] == 0:
            raise ValueError(
                "MD expects the same K samples per identity and modality; got {}".format(counts)
            )
        for left, right in itertools.combinations(range(3), 2):
            total = total + mmd_loss(sets[left], sets[right].detach())
            total = total + mmd_loss(sets[right], sets[left].detach())
    return total / (3.0 * identities.numel())
