"""Small YAML configuration layer for reproducible T0/T1/T2 runs."""

from __future__ import absolute_import, print_function

import copy

import yaml


DEFAULTS = {
    "experiment": "T2",
    "seed": 0,
    "data": {
        "root": "/data",
        "dataset_dir": "WHU-MARS",
        "filter_gd": False,
        "height": 256,
        "width": 128,
        "workers": 4,
        "test_batch": 128,
        "per_modality_batch": 24,
        "num_instances": 4,
        "random_erasing": 0.5,
    },
    "model": {
        "pretrained": True,
        "non_local": True,
        "gem": True,
    },
    "train": {
        "epochs": 80,
        "lr": 0.1,
        "momentum": 0.9,
        "weight_decay": 0.0005,
        "margin": 0.2,
        "eval_period": 1,
        "output_dir": "outputs/whu_tskd",
        "resume": "",
    },
    "loss": {
        "use_si": True,
        "use_triplet": True,
        "use_sm": True,
        "use_md": True,
        "triplet_scope": "joint_code",
        "sm_distance": "l1",
        "lambda_sm": 1.0,
        "lambda_md": 0.05,
        "md_start_epoch": 16,
    },
}


def _merge(base, update, path=""):
    for key, value in update.items():
        if key not in base:
            raise KeyError("Unknown configuration key: {}{}".format(path, key))
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise TypeError("Configuration section {}{} must be a mapping".format(path, key))
            _merge(base[key], value, path + key + ".")
        else:
            base[key] = value


def validate_config(config):
    name = config["experiment"].upper()
    expected = {
        "T0": (False, False, False, 0.0, 0.0),
        "T1": (True, True, False, 1.0, 0.0),
        "T2": (True, True, True, 1.0, 0.05),
    }
    if name not in expected:
        raise ValueError("experiment must be T0, T1, or T2")
    loss = config["loss"]
    actual = (
        bool(loss["use_si"]), bool(loss["use_sm"]), bool(loss["use_md"]),
        float(loss["lambda_sm"]), float(loss["lambda_md"])
    )
    if actual != expected[name]:
        raise ValueError("{} loss switches/weights do not match the fixed ablation definition".format(name))
    if not loss["use_triplet"] or loss["triplet_scope"] != "joint_code":
        raise ValueError("T0/T1/T2 all require TSKD joint_code batch-hard Triplet")
    if loss["sm_distance"] != "l1":
        raise ValueError("The main experiments use the released-code L1 SM distance")
    data = config["data"]
    if data["per_modality_batch"] % data["num_instances"]:
        raise ValueError("per_modality_batch must be divisible by num_instances")
    if loss["md_start_epoch"] < 2:
        raise ValueError("MD cannot start before SM prototypes are initialized")
    return config


def load_config(path):
    config = copy.deepcopy(DEFAULTS)
    with open(path, "r", encoding="utf-8") as stream:
        update = yaml.safe_load(stream) or {}
    _merge(config, update)
    return validate_config(config)
