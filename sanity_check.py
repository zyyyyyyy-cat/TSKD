"""CPU-friendly structural checks that do not require WHU-MARS images."""

from __future__ import absolute_import, print_function

import numpy as np
import torch
import tempfile
import copy
from pathlib import Path
from PIL import Image

from config import assert_checkpoint_compatible, load_config
from data_loader import build_loaders
from data_manager import build_whu_mars
from data_manager import MODALITIES
from eval_metrics import evaluate_whu
from loss import (MMD_loss, OriTripletLoss, identity_loss,
                  self_mimic_loss, three_modality_md)
from model import embed_net
from main import build_optimizer
from utils import PKMSampler, set_seed


def check_ablation_configs():
    expected = {
        "T0": (False, False, False),
        "T1": (True, True, False),
        "T2": (True, True, True),
    }
    root = Path(__file__).resolve().parent
    loaded = []
    for name, switches in expected.items():
        config = load_config(str(root / "configs" / "whu_{}.yaml".format(name.lower())))
        loaded.append(config)
        loss = config["loss"]
        assert (loss["use_si"], loss["use_sm"], loss["use_md"]) == switches
        assert loss["use_triplet"] and loss["triplet_scope"] == "joint_code"
        assert loss["md_start_epoch"] == 16
    for section in ("seed", "data", "model", "train"):
        assert loaded[0][section] == loaded[1][section] == loaded[2][section]
    assert loaded[0]["seed"] == 1234 and loaded[0]["train"]["nesterov"]
    assert_checkpoint_compatible(loaded[2], copy.deepcopy(loaded[2]), 4, 4)
    incompatible = copy.deepcopy(loaded[2])
    incompatible["model"]["gem"] = False
    try:
        assert_checkpoint_compatible(loaded[2], incompatible, 4, 4)
    except ValueError:
        pass
    else:
        raise AssertionError("Checkpoint compatibility check missed a GeM mismatch")
    print("[ok] T0/T1/T2 fixed loss switches and shared defaults")


def check_sampler():
    records = {}
    for modality_id, modality in enumerate(MODALITIES, start=1):
        records[modality] = [
            ("{}_{}_{}.jpg".format(modality, pid, index), pid, index % 2, modality_id)
            for pid in range(4) for index in range(pid + 1)
        ]
    sampler = PKMSampler(records, batch_size=4, num_instances=2,
                         modalities=MODALITIES)
    indices = list(iter(sampler))
    assert indices and all(len(item) == 3 for item in indices)
    for rgb, nir, tir in indices:
        pids = (records["RGB"][rgb][1], records["IR"][nir][1],
                records["Thermal"][tir][1])
        assert len(set(pids)) == 1
    for start in range(0, len(indices), 4):
        batch = indices[start:start + 4]
        if len(batch) == 4:
            pids = [records["RGB"][item[0]][1] for item in batch]
            unique, counts = np.unique(pids, return_counts=True)
            assert len(unique) == 2 and set(counts.tolist()) == {2}
    print("[ok] PKM sampler: P identities, K samples, three aligned modalities")


def check_dataset_and_loaders():
    with tempfile.TemporaryDirectory(prefix="whu_tskd_check_") as temp_dir:
        root = Path(temp_dir) / "WHU-MARS"
        for split in ("train", "query", "test"):
            for modality in MODALITIES:
                (root / split / modality).mkdir(parents=True, exist_ok=True)
        for modality_index, modality in enumerate(MODALITIES):
            for pid in range(4):
                for sample in range(2):
                    pixels = np.full(
                        (80, 40, 3), 30 + 20 * pid + 5 * modality_index + sample,
                        dtype=np.uint8
                    )
                    Image.fromarray(pixels).save(
                        root / "train" / modality /
                        "{:04d}_c{}_{}.jpg".format(pid, sample + 1, sample)
                    )
                Image.fromarray(pixels).save(
                    root / "query" / modality / "{:04d}_c1_q.jpg".format(pid)
                )
                Image.fromarray(pixels).save(
                    root / "test" / modality / "{:04d}_c2_g.jpg".format(pid)
                )
        dataset = build_whu_mars(temp_dir, verbose=False)
        train, sequential, evaluation, num_queries = build_loaders(
            dataset, per_modality_batch=4, num_instances=2, workers=0,
            test_batch=4, height=64, width=32, random_erasing=0.0,
            pin_memory=False
        )
        images, pids, camids, indices = next(iter(train))
        assert len(images) == len(camids) == len(indices) == 3
        assert all(tensor.shape == (4, 3, 64, 32) for tensor in images)
        assert len(torch.unique(pids)) == 2
        assert all(len(loader.dataset) == 8 for loader in sequential)
        assert all(len(loader.dataset) == 8 for loader in evaluation)
        assert num_queries == [4, 4, 4]
    print("[ok] WHU parser, shared PID mapping, transforms, collate, and loaders")


def check_model_and_losses():
    model = embed_net(4, pretrained=False, no_local="on", gm_pool="on")
    root = Path(__file__).resolve().parent
    optimizer = build_optimizer(
        model, load_config(str(root / "configs" / "whu_t2.yaml"))
    )
    assert optimizer.defaults["nesterov"] is True
    assert np.allclose(
        [group["lr"] for group in optimizer.param_groups], [0.01, 0.1]
    )
    model.train()
    inputs = [torch.randn(4, 3, 64, 32) for _ in range(3)]
    labels = torch.tensor([0, 0, 1, 1])
    features, logits = model(*inputs, modal=0)
    assert features.shape == (12, 2048)
    assert logits.shape == (12, 4)
    modality_features = list(features.split(4, dim=0))
    joint_labels = labels.repeat(3)
    confidence = [torch.rand(4).add(0.1) for _ in range(3)]
    prototypes = torch.randn(3, 4, 2048)
    prototypes.requires_grad_(False)

    si = identity_loss(logits, joint_labels, torch.cat(confidence))
    tri, _ = OriTripletLoss(margin=0.2)(features, joint_labels)
    sm = self_mimic_loss(modality_features, labels, confidence, prototypes)
    md = three_modality_md(modality_features, labels, MMD_loss())
    total = si + tri + sm + 0.05 * md
    assert torch.isfinite(total)
    total.backward()
    for name, stem in zip(("RGB", "NIR", "TIR"), model.stem_modules):
        gradient = stem.conv1.weight.grad
        assert gradient is not None and torch.isfinite(gradient).all()
        assert gradient.abs().sum().item() > 0
        print("[ok] {} stem receives gradient".format(name))
    shared_gradient = model.shared.layer1[0].conv1.weight.grad
    assert shared_gradient is not None and shared_gradient.abs().sum().item() > 0
    print("[ok] shared backbone and SI/Triplet/SM/MD backward")

    model.eval()
    with torch.no_grad():
        for modal in (1, 2, 3):
            args = [None, None, None]
            args[modal - 1] = inputs[modal - 1][:2]
            pre_bn, post_bn = model(*args, modal=modal)
            assert pre_bn.shape == post_bn.shape == (2, 2048)
            assert torch.isfinite(pre_bn).all() and torch.isfinite(post_bn).all()
    print("[ok] RGB/NIR/TIR independent inference")


def check_evaluator():
    # Two IDs per modality. Gallery positives use a different camera, ensuring
    # every query remains valid after WHU's all-same-camera exclusion.
    # Include both platforms while ensuring every direction has cross-camera
    # positives for both identities.
    q_pids = np.tile(np.array([0, 1, 0, 1]), 3)
    g_pids = np.tile(np.array([0, 1, 0, 1]), 3)
    q_camids = np.tile(np.array([0, 0, 5, 5]), 3)
    g_camids = np.tile(np.array([1, 1, 6, 6]), 3)
    q_modids = np.repeat(np.array([1, 2, 3]), 4)
    g_modids = np.repeat(np.array([1, 2, 3]), 4)
    centers = torch.eye(2, 8)
    per_modality = torch.cat((centers, centers), dim=0)
    qf = torch.cat([per_modality for _ in range(3)], dim=0)
    gf = qf.clone()
    overall, pairs, platforms = evaluate_whu(
        qf, gf, q_pids, g_pids, q_camids, g_camids, q_modids, g_modids,
        max_rank=10, query_chunk=2, print_fn=lambda _: None
    )
    assert overall[0][0] == 1.0 and len(pairs) == 9 and len(platforms) == 2
    assert all(result[0][0] == 1.0 for result in pairs.values())
    assert all(result[0][0] == 1.0 for result in platforms.values())
    print("[ok] overall, nine modality pairs, and A->G/G->A protocols")


def main():
    set_seed(1234, cuda=False)
    check_ablation_configs()
    check_sampler()
    check_dataset_and_loaders()
    check_model_and_losses()
    check_evaluator()
    print("All synthetic structural checks passed.")


if __name__ == "__main__":
    main()
