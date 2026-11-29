# TSKD on WHU-MARS (RGB/NIR/TIR)

This directory adapts the released TSKD implementation to the WHU-MARS
Any-Scenario ReID protocol.  It implements one ResNet50 model with independent
RGB/NIR/TIR stems, a shared deep backbone, and unified T0/T1/T2 ablations.

## Dataset layout

```text
<data-root>/WHU-MARS/
├── train/{RGB,IR,Thermal}/*.jpg
├── query/{RGB,IR,Thermal}/*.jpg
└── test/{RGB,IR,Thermal}/*.jpg
```

`IR` is NIR, `Thermal` is TIR, and `test` is the gallery.  Filenames must
contain `<pid>_c<camera>`.  Query/gallery PIDs stay original; one shared,
contiguous mapping is constructed for all three training modalities.

Install dependencies in a clean environment (the NumPy upper bound is needed
by SciPy/scikit-learn builds used for the GMM):

```bash
pip install -r requirements.txt
```

## Fixed ablations

| Run | Identity | Triplet | SM | MD |
| --- | --- | --- | --- | --- |
| T0 | CE | joint batch-hard | off | off |
| T1 | three independent GMM-weighted SI | joint batch-hard | L1 | off |
| T2 | three independent GMM-weighted SI | joint batch-hard | L1 | three-pair bidirectional MMD |

All three YAML files inherit the same seed, sampler, input, model, optimizer,
schedule, epoch count, and evaluation.  Configuration validation rejects a
T0/T1/T2 file whose loss switches no longer match the fixed definition.
The controlled WHU runs use seed 1234 and Nesterov SGD.

## Training

From this directory, replace `/path/to/datasets` with the parent directory of
`WHU-MARS`:

```bash
python main.py --config configs/whu_t0.yaml --data-root /path/to/datasets
python main.py --config configs/whu_t1.yaml --data-root /path/to/datasets
python main.py --config configs/whu_t2.yaml --data-root /path/to/datasets
```

For WHU-MARS-2337, use the same code with its local directory name:

```bash
python main.py --config configs/whu_t2.yaml \
  --data-root /path/to/datasets --dataset-dir WHU-MARS-2337
```

Each new run creates an isolated timestamped directory such as
`outputs/whu_tskd/t2_seed1234_20261129_153000/` and writes `last.pth`,
`best_rank1.pth`, and `train.log` there.  Resume with `--resume <checkpoint>`;
the resumed log continues in that checkpoint directory.

The first human-readable epoch is a common CE-only warm-up.  T1/T2 then fit
one GMM per modality and initialize all identity-modality prototypes.  From
epoch 2 they use SI + Triplet + SM.  T2 adds MD from human-readable epoch 16.
Learning-rate warm-up is independent: ten epochs, followed by the released
TSKD step schedule.

## Evaluation

```bash
python test.py --config configs/whu_t2.yaml \
  --checkpoint outputs/whu_tskd/<t2-run-directory>/best_rank1.pth \
  --data-root /path/to/datasets
```

The evaluator extracts each modality independently (`modal=1/2/3`), uses the
2048-D pre-BN GeM feature, applies L2 normalization, removes *all* same-camera
gallery images per query, and reports overall AS-ReID, all nine modality pairs,
and all-modality Aerial->Ground/Ground->Aerial retrieval.  Rank-k, mAP, and
mINP are reported.  Distance ranking is query-chunked to avoid allocating the
complete WHU-MARS distance matrix.

## No-data structural check

```bash
python sanity_check.py
```

This synthetic CPU check verifies configuration/checkpoint guards, Nesterov
SGD, P×M×K sampling, `(3B, 2048)` feature and
logit ordering, gradients through every stem and the shared backbone,
SI/Triplet/SM/MD backward, independent inference, and all nine evaluation
directions plus A->G/G->A.  It does not replace a real WHU-MARS training run.

The augmentation policy is an intentional WHU three-modality adaptation, not
a byte-for-byte reproduction of upstream TSKD.  It applies the same geometric
augmentation and torchvision Random Erasing to RGB/NIR/TIR, and does not use
the upstream extra RGB view or `ChannelAdapGray` path (the latter was used on
the thermal branch upstream).  ImageNet mean/std and bicubic resize are fixed
for this ResNet50 implementation; UAD's ViT preprocessing is not reused.

`semi_main.py`, `test_allepoch.py`, `test_regdb.py`, and
`pre_process_sysu.py` are retained only as untouched legacy SYSU/RegDB scripts
from the upstream repository.  They are not WHU-MARS entry points; use
`main.py` and `test.py` above.
