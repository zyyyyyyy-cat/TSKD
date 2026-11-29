"""WHU-MARS dataset parsing for the three-modality TSKD experiments."""

from __future__ import absolute_import, print_function

import glob
import os.path as osp
import re


MODALITIES = ("RGB", "IR", "Thermal")
MODALITY_IDS = {name: idx for idx, name in enumerate(MODALITIES, start=1)}
MODEL_MODALITIES = {"RGB": "RGB", "IR": "NIR", "Thermal": "TIR"}


class WHUMARS(object):
    """Parse the official WHU-MARS train/query/test directory structure."""

    pattern = re.compile(r"(\d+)_c(\d+)")

    def __init__(self, root, dataset_dir="WHU-MARS", modalities=MODALITIES,
                 filter_gd=False, verbose=True):
        self.modalities = tuple(modalities)
        if self.modalities != MODALITIES:
            raise ValueError(
                "This experiment requires modalities in the fixed order "
                "('RGB', 'IR', 'Thermal'); got {!r}".format(self.modalities)
            )
        self.dataset_dir = osp.join(osp.abspath(osp.expanduser(root)), dataset_dir)
        self.train_dir = osp.join(self.dataset_dir, "train")
        self.query_dir = osp.join(self.dataset_dir, "query")
        self.gallery_dir = osp.join(self.dataset_dir, "test")
        self._check_before_run()

        self.train = self._process_dir(self.train_dir, relabel=True)
        self.query = self._process_dir(
            self.query_dir, relabel=False, apply_filter=filter_gd
        )
        self.gallery = self._process_dir(
            self.gallery_dir, relabel=False, apply_filter=filter_gd
        )
        self.num_train_pids = len({r[1] for m in self.modalities for r in self.train[m]})
        self.num_train_imgs = sum(len(self.train[m]) for m in self.modalities)
        self.num_train_cams = len({r[2] for m in self.modalities for r in self.train[m]})
        self._validate_train_coverage()
        if verbose:
            self.print_statistics()

    def _check_before_run(self):
        for path in (self.dataset_dir, self.train_dir, self.query_dir,
                     self.gallery_dir):
            if not osp.isdir(path):
                raise RuntimeError("Required WHU-MARS directory is missing: {}".format(path))
        for split_dir in (self.train_dir, self.query_dir, self.gallery_dir):
            for modality in self.modalities:
                path = osp.join(split_dir, modality)
                if not osp.isdir(path):
                    raise RuntimeError("Required modality directory is missing: {}".format(path))

    def _iter_images(self, split_dir, modality):
        paths = glob.glob(osp.join(split_dir, modality, "*.jpg"))
        paths += glob.glob(osp.join(split_dir, modality, "*.jpeg"))
        paths += glob.glob(osp.join(split_dir, modality, "*.png"))
        return sorted(set(paths))

    def _parse_name(self, path):
        match = self.pattern.search(osp.basename(path))
        if match is None:
            raise ValueError(
                "WHU-MARS filename does not contain '<pid>_c<camid>': {}".format(path)
            )
        return tuple(map(int, match.groups()))

    @staticmethod
    def _keep_gd(pid, camid):
        return 1000 <= pid < 2000 and camid <= 5

    def _process_dir(self, split_dir, relabel=False, apply_filter=False):
        pids = set()
        paths_by_modality = {}
        for modality in self.modalities:
            records = []
            for path in self._iter_images(split_dir, modality):
                pid, camid = self._parse_name(path)
                if apply_filter and not self._keep_gd(pid, camid):
                    continue
                pids.add(pid)
                records.append((path, pid, camid))
            paths_by_modality[modality] = records

        pid2label = {pid: label for label, pid in enumerate(sorted(pids))}
        dataset = {}
        for modality in self.modalities:
            modality_id = MODALITY_IDS[modality]
            dataset[modality] = [
                (path, pid2label[pid] if relabel else pid, camid - 1, modality_id)
                for path, pid, camid in paths_by_modality[modality]
            ]
        return dataset

    def _validate_train_coverage(self):
        pid_sets = {
            modality: {record[1] for record in self.train[modality]}
            for modality in self.modalities
        }
        union = set().union(*pid_sets.values())
        missing = {
            modality: sorted(union - pids)
            for modality, pids in pid_sets.items() if pids != union
        }
        if missing:
            detail = ", ".join(
                "{} missing {} IDs".format(m, len(ids)) for m, ids in missing.items()
            )
            raise RuntimeError(
                "P x M x K sampling requires every training identity in every "
                "modality; {}".format(detail)
            )

    def print_statistics(self):
        print("=> WHU-MARS loaded from {}".format(self.dataset_dir))
        print("  split    ids    images  RGB/NIR/TIR")
        for name, split in (("train", self.train), ("query", self.query),
                            ("gallery", self.gallery)):
            ids = {r[1] for m in self.modalities for r in split[m]}
            counts = [len(split[m]) for m in self.modalities]
            print("  {:7s} {:4d} {:9d}  {}/{}/{}".format(
                name, len(ids), sum(counts), *counts
            ))


def build_whu_mars(root, dataset_dir="WHU-MARS", filter_gd=False, verbose=True):
    return WHUMARS(root, dataset_dir=dataset_dir, filter_gd=filter_gd,
                   verbose=verbose)
