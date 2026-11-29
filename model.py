"""TSKD ResNet50 with RGB/NIR/TIR stems and a shared deep backbone."""

from __future__ import absolute_import, print_function

import torch
import torch.nn as nn
from torch.nn import init

from resnet import resnet50


class Normalize(nn.Module):
    def __init__(self, power=2):
        super(Normalize, self).__init__()
        self.power = power

    def forward(self, x):
        norm = x.pow(self.power).sum(1, keepdim=True).clamp_min(1e-12)
        norm = norm.pow(1.0 / self.power)
        return x.div(norm)


class NonLocal(nn.Module):
    """Non-local block kept compatible with the released TSKD code."""

    def __init__(self, in_channels):
        super(NonLocal, self).__init__()
        self.in_channels = in_channels
        # The official implementation uses one intermediate channel.  Keeping
        # this value preserves its actual architecture rather than silently
        # replacing it with a conventional in_channels//2 block.
        self.inter_channels = 1
        self.g = nn.Conv2d(in_channels, self.inter_channels, 1)
        self.theta = nn.Conv2d(in_channels, self.inter_channels, 1)
        self.phi = nn.Conv2d(in_channels, self.inter_channels, 1)
        self.W = nn.Sequential(
            nn.Conv2d(self.inter_channels, in_channels, 1),
            nn.BatchNorm2d(in_channels),
        )
        nn.init.constant_(self.W[1].weight, 0.0)
        nn.init.constant_(self.W[1].bias, 0.0)

    def forward(self, x):
        batch_size = x.size(0)
        g_x = self.g(x).view(batch_size, self.inter_channels, -1).permute(0, 2, 1)
        theta_x = self.theta(x).view(batch_size, self.inter_channels, -1).permute(0, 2, 1)
        phi_x = self.phi(x).view(batch_size, self.inter_channels, -1)
        affinity = torch.matmul(theta_x, phi_x) / phi_x.size(-1)
        y = torch.matmul(affinity, g_x).permute(0, 2, 1).contiguous()
        y = y.view(batch_size, self.inter_channels, *x.shape[2:])
        return self.W(y) + x


def weights_init_kaiming(module):
    name = module.__class__.__name__
    if "Linear" in name:
        init.kaiming_normal_(module.weight, a=0, mode="fan_out")
        if module.bias is not None:
            init.zeros_(module.bias)
    elif "BatchNorm1d" in name:
        init.normal_(module.weight, 1.0, 0.01)
        init.zeros_(module.bias)


def weights_init_classifier(module):
    if isinstance(module, nn.Linear):
        init.normal_(module.weight, 0, 0.001)
        if module.bias is not None:
            init.zeros_(module.bias)


class ModalityStem(nn.Module):
    def __init__(self, pretrained=True):
        super(ModalityStem, self).__init__()
        network = resnet50(
            pretrained=pretrained, last_conv_stride=1, last_conv_dilation=1
        )
        self.conv1 = network.conv1
        self.bn1 = network.bn1
        self.relu = network.relu
        self.maxpool = network.maxpool

    def forward(self, x):
        return self.maxpool(self.relu(self.bn1(self.conv1(x))))


class SharedBackbone(nn.Module):
    def __init__(self, pretrained=True):
        super(SharedBackbone, self).__init__()
        network = resnet50(
            pretrained=pretrained, last_conv_stride=1, last_conv_dilation=1
        )
        self.layer1 = network.layer1
        self.layer2 = network.layer2
        self.layer3 = network.layer3
        self.layer4 = network.layer4


class embed_net(nn.Module):
    """Three-stem TSKD network.

    ``modal=0`` consumes three tensors and concatenates them in RGB/NIR/TIR
    order.  ``modal=1/2/3`` independently selects RGB/NIR/TIR for inference or
    full-training-set statistics.  The pre-BN 2048-D GeM feature is used by
    Triplet, SM, MD, and WHU retrieval; logits are computed from the shared
    BNNeck.
    """

    feature_dim = 2048

    def __init__(self, class_num, no_local="on", gm_pool="on",
                 arch="resnet50", pretrained=True):
        super(embed_net, self).__init__()
        if arch != "resnet50":
            raise ValueError("The WHU TSKD implementation is fixed to ResNet50")
        self.rgb_stem = ModalityStem(pretrained=pretrained)
        self.nir_stem = ModalityStem(pretrained=pretrained)
        self.tir_stem = ModalityStem(pretrained=pretrained)
        self.shared = SharedBackbone(pretrained=pretrained)
        self.non_local = no_local == "on"
        self.gm_pool = gm_pool == "on"

        layer_counts = (3, 4, 6, 3)
        non_counts = (0, 2, 3, 0)
        channels = (256, 512, 1024, 2048)
        self.non_local_blocks = nn.ModuleList([
            nn.ModuleList([NonLocal(channels[i]) for _ in range(non_counts[i])])
            for i in range(4)
        ])
        self.non_local_indices = [
            sorted(layer_counts[i] - (j + 1) for j in range(non_counts[i]))
            for i in range(4)
        ]

        self.bottleneck = nn.BatchNorm1d(self.feature_dim)
        self.bottleneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(self.feature_dim, class_num, bias=False)
        self.bottleneck.apply(weights_init_kaiming)
        self.classifier.apply(weights_init_classifier)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    @property
    def stem_modules(self):
        return (self.rgb_stem, self.nir_stem, self.tir_stem)

    def _select_stem(self, x_rgb, x_nir, x_tir, modal):
        if modal == 0:
            if x_rgb is None or x_nir is None or x_tir is None:
                raise ValueError("modal=0 requires RGB, NIR, and TIR tensors")
            return torch.cat((self.rgb_stem(x_rgb), self.nir_stem(x_nir),
                              self.tir_stem(x_tir)), dim=0)
        if modal == 1:
            return self.rgb_stem(x_rgb)
        if modal == 2:
            return self.nir_stem(x_nir)
        if modal == 3:
            return self.tir_stem(x_tir)
        raise ValueError("modal must be 0 (joint), 1 (RGB), 2 (NIR), or 3 (TIR)")

    def _shared_forward(self, x):
        layers = (self.shared.layer1, self.shared.layer2,
                  self.shared.layer3, self.shared.layer4)
        for layer_index, layer in enumerate(layers):
            block_index = 0
            indices = self.non_local_indices[layer_index]
            for index, residual_block in enumerate(layer):
                x = residual_block(x)
                if self.non_local and block_index < len(indices) and index == indices[block_index]:
                    x = self.non_local_blocks[layer_index][block_index](x)
                    block_index += 1
        return x

    def forward(self, x_rgb=None, x_nir=None, x_tir=None, modal=0,
                return_logits=False):
        x = self._select_stem(x_rgb, x_nir, x_tir, modal)
        x = self._shared_forward(x)
        if self.gm_pool:
            flat = x.view(x.size(0), x.size(1), -1)
            pre_bn = (torch.mean(flat.pow(3.0), dim=-1) + 1e-12).pow(1.0 / 3.0)
        else:
            pre_bn = self.avgpool(x).flatten(1)
        post_bn = self.bottleneck(pre_bn)
        logits = self.classifier(post_bn)
        if self.training or return_logits:
            return pre_bn, logits
        # Keep retrieval features raw here.  WHU evaluation performs the
        # explicit L2 normalization, matching the UAD pre-BN protocol and
        # avoiding a hidden model-side choice between pre/post-BN features.
        return pre_bn, post_bn
