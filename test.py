"""Evaluate a trained three-modality TSKD checkpoint on WHU-MARS."""

from __future__ import absolute_import, print_function

import argparse

import torch

from config import assert_checkpoint_compatible, load_config
from data_loader import build_loaders
from data_manager import build_whu_mars
from main import run_evaluation
from model import embed_net
from utils import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="WHU-MARS TSKD evaluation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    if args.data_root is not None:
        config["data"]["root"] = args.data_root
    if args.dataset_dir is not None:
        config["data"]["dataset_dir"] = args.dataset_dir
    device = torch.device(args.device if torch.cuda.is_available() or "cuda" not in args.device else "cpu")
    set_seed(config["seed"], cuda=device.type == "cuda")

    data_config = config["data"]
    dataset = build_whu_mars(
        data_config["root"], dataset_dir=data_config["dataset_dir"],
        filter_gd=data_config["filter_gd"]
    )
    _, _, eval_loaders, num_queries = build_loaders(
        dataset,
        per_modality_batch=data_config["per_modality_batch"],
        num_instances=data_config["num_instances"],
        workers=data_config["workers"], test_batch=data_config["test_batch"],
        height=data_config["height"], width=data_config["width"],
        random_erasing=data_config["random_erasing"],
        pin_memory=device.type == "cuda",
    )
    checkpoint = torch.load(args.checkpoint, map_location=device)
    assert_checkpoint_compatible(
        config, checkpoint.get("config"),
        num_classes=dataset.num_train_pids,
        saved_num_classes=checkpoint.get("num_classes"),
        context="evaluation checkpoint",
    )
    model = embed_net(
        dataset.num_train_pids,
        no_local="on" if config["model"]["non_local"] else "off",
        gm_pool="on" if config["model"]["gem"] else "off",
        pretrained=False,
    ).to(device)
    state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint["net"]
    model.load_state_dict(state_dict)
    print("Loaded checkpoint {} (epoch {})".format(
        args.checkpoint, checkpoint.get("epoch", "unknown")
    ))
    run_evaluation(model, eval_loaders, num_queries, device)


if __name__ == "__main__":
    main()
