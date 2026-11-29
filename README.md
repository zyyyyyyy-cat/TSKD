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

Each run writes `last.pth`, `best_rank1.pth`, and `train.log` under
`outputs/whu_tskd/<t0|t1|t2>/` unless `--output-dir` overrides the base path.
Resume with `--resume <checkpoint>`.

The first human-readable epoch is a common CE-only warm-up.  T1/T2 then fit
one GMM per modality and initialize all identity-modality prototypes.  From
epoch 2 they use SI + Triplet + SM.  T2 adds MD from human-readable epoch 16.
Learning-rate warm-up is independent: ten epochs, followed by the released
TSKD step schedule.

## Evaluation

```bash
python test.py --config configs/whu_t2.yaml \
  --checkpoint outputs/whu_tskd/t2/best_rank1.pth \
  --data-root /path/to/datasets
```

The evaluator extracts each modality independently (`modal=1/2/3`), uses the
2048-D pre-BN GeM feature, applies L2 normalization, removes *all* same-camera
gallery images per query, and reports overall AS-ReID plus all nine modality
pairs.  Rank-k, mAP, and mINP are reported.  Distance ranking is query-chunked
to avoid allocating the complete WHU-MARS distance matrix.

## No-data structural check

```bash
python sanity_check.py
```

This synthetic CPU check verifies P×M×K sampling, `(3B, 2048)` feature and
logit ordering, gradients through every stem and the shared backbone,
SI/Triplet/SM/MD backward, independent inference, and all nine evaluation
directions.  It does not replace a real WHU-MARS training run.

`semi_main.py`, `test_allepoch.py`, `test_regdb.py`, and
`pre_process_sysu.py` are retained only as untouched legacy SYSU/RegDB scripts
from the upstream repository.  They are not WHU-MARS entry points; use
`main.py` and `test.py` above.
