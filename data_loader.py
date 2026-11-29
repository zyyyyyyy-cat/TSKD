"""Three-modality WHU-MARS datasets and loader construction."""

from __future__ import absolute_import, print_function

import os.path as osp

import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from data_manager import MODALITIES
from utils import PKMSampler

ImageFile.LOAD_TRUNCATED_IMAGES = True


def read_image(path):
    if not osp.isfile(path):
        raise IOError("Image does not exist: {}".format(path))
    with Image.open(path) as image:
        return image.convert("RGB")


class ThreeModalTrainDataset(Dataset):
    """Read the same identity from RGB, NIR, and TIR for a tuple index."""

    def __init__(self, records, transform=None, modalities=MODALITIES):
        self.records = records
        self.modalities = tuple(modalities)
        self.transform = transform

    def __len__(self):
        # Sampler length is expressed per modality, like UAD IMS_PER_BATCH.
        return sum(len(self.records[m]) for m in self.modalities)

    def __getitem__(self, index):
        if not isinstance(index, (tuple, list)) or len(index) != len(self.modalities):
            raise TypeError("ThreeModalTrainDataset expects an RGB/NIR/TIR index tuple")
        images, camids, sample_indices = [], [], []
        shared_pid = None
        for modality, sample_index in zip(self.modalities, index):
            path, pid, camid, _ = self.records[modality][int(sample_index)]
            if shared_pid is None:
                shared_pid = pid
            elif pid != shared_pid:
                raise RuntimeError("PKM sampler returned mismatched identities")
            image = read_image(path)
            if self.transform is not None:
                image = self.transform(image)
            images.append(image)
            camids.append(camid)
            sample_indices.append(int(sample_index))
        return images, shared_pid, camids, sample_indices


class SequentialModalityDataset(Dataset):
    """Stable, one-pass view used for GMM, prototypes, query, and gallery."""

    def __init__(self, records, modality, transform=None):
        self.records = records[modality]
        self.modality = modality
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, pid, camid, modality_id = self.records[index]
        image = read_image(path)
        if self.transform is not None:
            image = self.transform(image)
        return image, pid, camid, modality_id, index, osp.basename(path)


def train_collate(batch):
    images, pids, camids, indices = zip(*batch)
    num_modalities = len(images[0])
    image_batches = [
        torch.stack([sample[m] for sample in images], dim=0)
        for m in range(num_modalities)
    ]
    camera_batches = [
        torch.tensor([sample[m] for sample in camids], dtype=torch.long)
        for m in range(num_modalities)
    ]
    index_batches = [
        torch.tensor([sample[m] for sample in indices], dtype=torch.long)
        for m in range(num_modalities)
    ]
    return image_batches, torch.tensor(pids, dtype=torch.long), camera_batches, index_batches


def sequential_collate(batch):
    images, pids, camids, modality_ids, indices, names = zip(*batch)
    return (
        torch.stack(images, dim=0),
        torch.tensor(pids, dtype=torch.long),
        torch.tensor(camids, dtype=torch.long),
        torch.tensor(modality_ids, dtype=torch.long),
        torch.tensor(indices, dtype=torch.long),
        names,
    )


def build_transforms(height=256, width=128, random_erasing=0.5):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    train_ops = [
        transforms.Resize((height, width), interpolation=Image.BICUBIC),
        transforms.Pad(10),
        transforms.RandomCrop((height, width)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]
    if random_erasing > 0:
        train_ops.append(transforms.RandomErasing(p=random_erasing, value="random"))
    test_ops = [
        transforms.Resize((height, width), interpolation=Image.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]
    return transforms.Compose(train_ops), transforms.Compose(test_ops)


def build_loaders(dataset, per_modality_batch=24, num_instances=4,
                  workers=4, test_batch=128, height=256, width=128,
                  random_erasing=0.5, pin_memory=True):
    """Build PKM training, three stable training, and three test loaders."""
    if per_modality_batch % num_instances:
        raise ValueError("per_modality_batch must be divisible by num_instances")
    train_transform, test_transform = build_transforms(
        height=height, width=width, random_erasing=random_erasing
    )
    train_set = ThreeModalTrainDataset(dataset.train, transform=train_transform)
    sampler = PKMSampler(
        dataset.train, batch_size=per_modality_batch,
        num_instances=num_instances, modalities=MODALITIES
    )
    train_loader = DataLoader(
        train_set, batch_size=per_modality_batch, sampler=sampler,
        num_workers=workers, collate_fn=train_collate, drop_last=True,
        pin_memory=pin_memory
    )

    sequential_loaders, eval_loaders, num_queries = [], [], []
    for modality in MODALITIES:
        sequential_loaders.append(DataLoader(
            SequentialModalityDataset(dataset.train, modality, test_transform),
            batch_size=test_batch, shuffle=False, num_workers=workers,
            collate_fn=sequential_collate, pin_memory=pin_memory
        ))
        merged = {
            modality: dataset.query[modality] + dataset.gallery[modality]
        }
        eval_loaders.append(DataLoader(
            SequentialModalityDataset(merged, modality, test_transform),
            batch_size=test_batch, shuffle=False, num_workers=workers,
            collate_fn=sequential_collate, pin_memory=pin_memory
        ))
        num_queries.append(len(dataset.query[modality]))
    return train_loader, sequential_loaders, eval_loaders, num_queries
