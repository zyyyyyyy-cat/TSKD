"""Train TSKD T0/T1/T2 on RGB/NIR/TIR WHU-MARS."""

from __future__ import absolute_import, print_function

import argparse
import datetime
import json
import os
import os.path as osp
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from config import assert_checkpoint_compatible, load_config
from data_loader import build_loaders
from data_manager import MODALITIES, build_whu_mars
from eval_metrics import evaluate_whu
from loss import (MMD_loss, OriTripletLoss, identity_loss,
                  self_mimic_loss, three_modality_md)
from model import embed_net
from utils import AverageMeter, Logger, set_seed


def parse_args():
    parser = argparse.ArgumentParser(
        description="Three-modality TSKD training on WHU-MARS"
    )
    parser.add_argument("--config", required=True, help="T0/T1/T2 YAML config")
    parser.add_argument("--data-root", default=None, help="override data.root")
    parser.add_argument("--dataset-dir", default=None, help="override data.dataset_dir")
    parser.add_argument("--resume", default=None, help="override train.resume")
    parser.add_argument("--output-dir", default=None, help="override train.output_dir")
    parser.add_argument("--device", default="cuda", help="cuda, cuda:0, or cpu")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="disable ImageNet initialization (debug only)")
    return parser.parse_args()


def apply_overrides(config, args):
    if args.data_root is not None:
        config["data"]["root"] = args.data_root
    if args.dataset_dir is not None:
        config["data"]["dataset_dir"] = args.dataset_dir
    if args.resume is not None:
        config["train"]["resume"] = args.resume
    if args.output_dir is not None:
        config["train"]["output_dir"] = args.output_dir
    if args.no_pretrained:
        config["model"]["pretrained"] = False
    return config


def model_call_single(model, images, modal, return_logits=False):
    inputs = [None, None, None]
    inputs[modal - 1] = images
    return model(*inputs, modal=modal, return_logits=return_logits)


def adjust_learning_rate(optimizer, base_lr, human_epoch):
    zero_based = human_epoch - 1
    if zero_based < 10:
        lr = base_lr * (zero_based + 1) / 10.0
    elif zero_based < 20:
        lr = base_lr
    elif zero_based < 40:
        lr = base_lr * 0.1
    else:
        lr = base_lr * 0.01
    optimizer.param_groups[0]["lr"] = lr * 0.1
    optimizer.param_groups[1]["lr"] = lr
    return lr


def build_optimizer(model, config):
    head_parameters = list(model.bottleneck.parameters()) + list(model.classifier.parameters())
    head_ids = {id(parameter) for parameter in head_parameters}
    backbone_parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in head_ids
    ]
    train_config = config["train"]
    return torch.optim.SGD(
        [
            {"params": backbone_parameters, "lr": train_config["lr"] * 0.1},
            {"params": head_parameters, "lr": train_config["lr"]},
        ],
        momentum=train_config["momentum"],
        weight_decay=train_config["weight_decay"],
        nesterov=train_config["nesterov"],
    )


def estimate_confidences(model, sequential_loaders, device, seed):
    """Fit an independent two-component GMM to each modality's CE losses."""
    try:
        from sklearn.mixture import GaussianMixture
    except ImportError as error:
        raise RuntimeError("scikit-learn is required for SI GMM estimation") from error

    was_training = model.training
    model.eval()
    all_confidences = []
    for modal, loader in enumerate(sequential_loaders, start=1):
        losses = np.empty(len(loader.dataset), dtype=np.float64)
        seen = np.zeros(len(loader.dataset), dtype=np.bool_)
        with torch.no_grad():
            for images, labels, _, _, indices, _ in loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                _, logits = model_call_single(
                    model, images, modal=modal, return_logits=True
                )
                batch_losses = F.cross_entropy(logits, labels, reduction="none")
                numpy_indices = indices.numpy()
                losses[numpy_indices] = batch_losses.cpu().numpy()
                seen[numpy_indices] = True
        if not seen.all():
            raise RuntimeError("Sequential GMM loader did not visit every sample exactly once")
        loss_range = losses.max() - losses.min()
        if not np.isfinite(losses).all():
            raise FloatingPointError("Non-finite CE encountered during GMM estimation")
        if loss_range <= 1e-12:
            confidence = np.ones_like(losses, dtype=np.float32)
            print("Warning: modality {} CE is constant; SI confidence set to 1".format(modal))
        else:
            normalized = ((losses - losses.min()) / (loss_range + 1e-12)).reshape(-1, 1)
            gmm = GaussianMixture(
                n_components=2, max_iter=100, tol=1e-2,
                reg_covar=5e-4, random_state=seed
            )
            gmm.fit(normalized)
            low_loss_component = int(np.argmin(gmm.means_.reshape(-1)))
            confidence = gmm.predict_proba(normalized)[:, low_loss_component].astype(np.float32)
        all_confidences.append(confidence)
        print("GMM {}: n={}, confidence mean={:.4f}, min={:.4f}, max={:.4f}".format(
            MODALITIES[modal - 1], len(confidence), float(confidence.mean()),
            float(confidence.min()), float(confidence.max())
        ))
    model.train(was_training)
    return all_confidences


def compute_prototypes(model, sequential_loaders, confidences,
                       num_classes, device):
    """Compute sum_i(w_i f_i) / N for every identity and modality."""
    was_training = model.training
    model.eval()
    prototypes = torch.zeros(3, num_classes, model.feature_dim, device=device)
    counts = torch.zeros(3, num_classes, device=device)
    with torch.no_grad():
        for modality_index, loader in enumerate(sequential_loaders):
            modal = modality_index + 1
            confidence_array = confidences[modality_index]
            for images, labels, _, _, indices, _ in loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                features, _ = model_call_single(
                    model, images, modal=modal, return_logits=True
                )
                weights = torch.from_numpy(confidence_array[indices.numpy()]).to(
                    device=device, dtype=features.dtype
                )
                prototypes[modality_index].index_add_(
                    0, labels, features * weights.unsqueeze(1)
                )
                counts[modality_index].index_add_(
                    0, labels, torch.ones_like(weights)
                )
    if torch.any(counts == 0):
        missing = torch.nonzero(counts == 0, as_tuple=False).cpu().tolist()
        raise RuntimeError("Cannot initialize SM prototypes; empty identity/modality cells: {}".format(missing[:10]))
    prototypes = prototypes / counts.unsqueeze(2)
    prototypes.requires_grad_(False)
    model.train(was_training)
    return prototypes


def train_one_epoch(model, loader, optimizer, triplet_criterion, mmd_criterion,
                    config, epoch, confidences, prototypes, device):
    model.train()
    meters = {name: AverageMeter() for name in (
        "total", "id", "tri", "sm", "md", "weighted_sm", "weighted_md"
    )}
    correct_id = correct_tri = total = 0
    warmup = epoch == 1
    loss_config = config["loss"]
    start = time.time()
    for batch_index, (images, pids, _, sample_indices) in enumerate(loader):
        images = [tensor.to(device, non_blocking=True) for tensor in images]
        pids = pids.to(device, non_blocking=True)
        features, logits = model(*images, modal=0)
        batch_size = pids.numel()
        if features.shape != (3 * batch_size, model.feature_dim):
            raise RuntimeError("Unexpected joint feature shape: {}".format(tuple(features.shape)))
        features_by_modality = list(features.split(batch_size, dim=0))
        labels = pids.repeat(3)

        confidence_tensors = None
        if loss_config["use_si"] and not warmup:
            confidence_tensors = [
                torch.from_numpy(confidences[m][sample_indices[m].numpy()]).to(
                    device=device, dtype=features.dtype
                ) for m in range(3)
            ]
            loss_id = identity_loss(logits, labels, torch.cat(confidence_tensors))
        else:
            loss_id = identity_loss(logits, labels)

        zero = features.sum() * 0.0
        loss_tri, tri_correct = (zero, 0)
        if loss_config["use_triplet"] and not warmup:
            loss_tri, tri_correct = triplet_criterion(features, labels)

        loss_sm = zero
        if loss_config["use_sm"] and not warmup:
            if prototypes is None or confidence_tensors is None:
                raise RuntimeError("SM was enabled before confidences/prototypes were initialized")
            loss_sm = self_mimic_loss(
                features_by_modality, pids, confidence_tensors, prototypes
            )

        loss_md = zero
        if (loss_config["use_md"] and not warmup and
                epoch >= loss_config["md_start_epoch"]):
            loss_md = three_modality_md(
                features_by_modality, pids, mmd_loss=mmd_criterion
            )

        weighted_sm = loss_config["lambda_sm"] * loss_sm
        weighted_md = loss_config["lambda_md"] * loss_md
        loss = loss_id + loss_tri + weighted_sm + weighted_md
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite total loss at epoch {}, batch {}".format(epoch, batch_index))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        sample_count = labels.numel()
        for name, value in (("total", loss), ("id", loss_id), ("tri", loss_tri),
                            ("sm", loss_sm), ("md", loss_md),
                            ("weighted_sm", weighted_sm),
                            ("weighted_md", weighted_md)):
            meters[name].update(value.detach().item(), sample_count)
        correct_id += logits.argmax(dim=1).eq(labels).sum().item()
        correct_tri += tri_correct
        total += sample_count
        if batch_index % 50 == 0:
            print("Epoch {:03d} [{:04d}/{:04d}] total {:.4f} id {:.4f} tri {:.4f} "
                  "sm {:.4f} (weighted {:.4f}) md {:.4f} (weighted {:.4f})".format(
                epoch, batch_index, len(loader), meters["total"].avg,
                meters["id"].avg, meters["tri"].avg, meters["sm"].avg,
                meters["weighted_sm"].avg, meters["md"].avg,
                meters["weighted_md"].avg
            ))
    elapsed = time.time() - start
    print("Epoch {:03d} finished in {:.1f}s: loss {:.4f}, ID acc {:.2%}, "
          "Triplet acc {:.2%}".format(
        epoch, elapsed, meters["total"].avg, correct_id / max(total, 1),
        correct_tri / max(total if not warmup else 1, 1)
    ))
    return {name: meter.avg for name, meter in meters.items()}


def extract_evaluation_features(model, loaders, num_queries, device):
    model.eval()
    q_features, g_features = [], []
    q_pids, g_pids, q_camids, g_camids, q_modids, g_modids = [], [], [], [], [], []
    with torch.no_grad():
        for modal, (loader, num_query) in enumerate(zip(loaders, num_queries), start=1):
            features, pids, camids, modids = [], [], [], []
            for images, pid, camid, modid, _, _ in loader:
                images = images.to(device, non_blocking=True)
                pre_bn, _ = model_call_single(model, images, modal=modal)
                features.append(pre_bn.cpu())
                pids.extend(pid.tolist())
                camids.extend(camid.tolist())
                modids.extend(modid.tolist())
            features = torch.cat(features, dim=0)
            q_features.append(features[:num_query])
            g_features.append(features[num_query:])
            q_pids.extend(pids[:num_query]); g_pids.extend(pids[num_query:])
            q_camids.extend(camids[:num_query]); g_camids.extend(camids[num_query:])
            q_modids.extend(modids[:num_query]); g_modids.extend(modids[num_query:])
    return (
        torch.cat(q_features), torch.cat(g_features),
        np.asarray(q_pids), np.asarray(g_pids),
        np.asarray(q_camids), np.asarray(g_camids),
        np.asarray(q_modids), np.asarray(g_modids),
    )


def run_evaluation(model, loaders, num_queries, device):
    arrays = extract_evaluation_features(model, loaders, num_queries, device)
    return evaluate_whu(
        arrays[0], arrays[1], arrays[2], arrays[3], arrays[4], arrays[5],
        arrays[6], arrays[7]
    )


def save_checkpoint(path, model, optimizer, epoch, best_rank1, prototypes,
                    config, num_classes):
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_rank1": best_rank1,
        "prototypes": None if prototypes is None else prototypes.cpu(),
        "config": config,
        "num_classes": int(num_classes),
    }, path)


def main():
    args = parse_args()
    config = apply_overrides(load_config(args.config), args)
    device = torch.device(args.device if torch.cuda.is_available() or "cuda" not in args.device else "cpu")
    if "cuda" in args.device and device.type == "cpu":
        print("Warning: CUDA is unavailable; falling back to CPU")
    set_seed(config["seed"], cuda=device.type == "cuda")

    resume = config["train"]["resume"]
    if resume:
        # A resumed run continues in its checkpoint directory unless the user
        # explicitly supplied a new output base.
        output_dir = (osp.dirname(osp.abspath(resume)) if args.output_dir is None
                      else osp.abspath(args.output_dir))
    else:
        run_name = config["train"]["run_name"].strip()
        if not run_name:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            run_name = "{}_seed{}_{}".format(
                config["experiment"].lower(), config["seed"], timestamp
            )
        output_dir = osp.join(config["train"]["output_dir"], run_name)
    if not resume and osp.isdir(output_dir) and os.listdir(output_dir):
        raise FileExistsError(
            "Refusing to mix a new run with existing outputs: {}".format(output_dir)
        )
    os.makedirs(output_dir, exist_ok=True)
    sys.stdout = Logger(osp.join(output_dir, "train.log"))
    print(json.dumps(config, indent=2, ensure_ascii=False))

    data_config = config["data"]
    dataset = build_whu_mars(
        data_config["root"], dataset_dir=data_config["dataset_dir"],
        filter_gd=data_config["filter_gd"]
    )
    train_loader, sequential_loaders, eval_loaders, num_queries = build_loaders(
        dataset,
        per_modality_batch=data_config["per_modality_batch"],
        num_instances=data_config["num_instances"],
        workers=data_config["workers"], test_batch=data_config["test_batch"],
        height=data_config["height"], width=data_config["width"],
        random_erasing=data_config["random_erasing"],
        pin_memory=device.type == "cuda",
    )
    model_config = config["model"]
    model = embed_net(
        dataset.num_train_pids,
        no_local="on" if model_config["non_local"] else "off",
        gm_pool="on" if model_config["gem"] else "off",
        pretrained=model_config["pretrained"],
    ).to(device)
    optimizer = build_optimizer(model, config)
    triplet = OriTripletLoss(margin=config["train"]["margin"]).to(device)
    mmd = MMD_loss(kernel_mul=2.0, kernel_num=5).to(device)

    start_epoch, best_rank1, prototypes = 1, 0.0, None
    if resume:
        checkpoint = torch.load(resume, map_location=device)
        assert_checkpoint_compatible(
            config, checkpoint.get("config"),
            num_classes=dataset.num_train_pids,
            saved_num_classes=checkpoint.get("num_classes"),
            context="resume checkpoint",
        )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_rank1 = float(checkpoint.get("best_rank1", 0.0))
        if checkpoint.get("prototypes") is not None:
            prototypes = checkpoint["prototypes"].to(device)
            prototypes.requires_grad_(False)
        print("Resumed {} at human epoch {}".format(resume, start_epoch))

    confidences = None
    for epoch in range(start_epoch, config["train"]["epochs"] + 1):
        lr = adjust_learning_rate(optimizer, config["train"]["lr"], epoch)
        print("\n=== {} epoch {}/{} (head lr {:.6g}) ===".format(
            config["experiment"], epoch, config["train"]["epochs"], lr
        ))
        if config["loss"]["use_si"] and epoch > 1:
            confidences = estimate_confidences(
                model, sequential_loaders, device, config["seed"] + epoch
            )
        train_one_epoch(
            model, train_loader, optimizer, triplet, mmd, config, epoch,
            confidences, prototypes, device
        )

        if config["loss"]["use_si"]:
            # Warm-up creates the first valid confidence/prototype state.  In
            # later epochs prototypes use the fixed confidence estimated before
            # that epoch and the newly trained feature extractor.
            if confidences is None:
                confidences = estimate_confidences(
                    model, sequential_loaders, device, config["seed"] + epoch
                )
            prototypes = compute_prototypes(
                model, sequential_loaders, confidences,
                dataset.num_train_pids, device
            )

        rank1 = None
        if epoch % config["train"]["eval_period"] == 0:
            overall, _, _ = run_evaluation(model, eval_loaders, num_queries, device)
            rank1 = float(overall[0][0])
            best_rank1 = max(best_rank1, rank1)
        last_path = osp.join(output_dir, "last.pth")
        save_checkpoint(
            last_path, model, optimizer, epoch, best_rank1, prototypes,
            config, dataset.num_train_pids
        )
        if rank1 is not None and rank1 >= best_rank1:
            save_checkpoint(
                osp.join(output_dir, "best_rank1.pth"), model, optimizer,
                epoch, best_rank1, prototypes, config, dataset.num_train_pids
            )
    print("Training finished. Best overall AS-ReID Rank-1: {:.2%}".format(best_rank1))


if __name__ == "__main__":
    main()
