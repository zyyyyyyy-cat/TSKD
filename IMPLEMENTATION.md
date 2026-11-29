# WHU-MARS three-modality implementation notes

## Active data flow

1. `data_manager.py` parses `train/query/test` and assigns modality IDs
   RGB=1, NIR=2, TIR=3.
2. `PKMSampler` selects P identities and K images from each modality.  With
   the default P=6 and K=4, the DataLoader batch has B=24 tuple samples and
   the model receives three tensors of shape `(24,3,256,128)`.
3. The three stems produce `(24,64,64,32)` tensors.  They are concatenated in
   RGB/NIR/TIR order and sent through shared ResNet layer1-layer4, released
   TSKD Non-local blocks, and GeM.
4. Training returns pre-BN features `(72,2048)` and shared-classifier logits
   `(72,C)`.  Labels and confidences use exactly `[Y,Y,Y]` ordering.
5. Evaluation calls one stem at a time, retains raw pre-BN features, and lets
   the WHU evaluator perform L2 normalization.

## Loss and gradient flow

- CE/SI acts on shared BNNeck logits.  SI weights each per-sample CE by the
  corresponding modality-local GMM posterior and divides by `3B`; confidence
  is supervision and receives no gradient.
- Joint Batch Hard Triplet acts on all `(3B,2048)` pre-BN features, matching
  the released code's actual final call.  Positives may cross modalities.
- SM acts on pre-BN features.  Each modality term is confidence-weighted mean
  L1 to the previous epoch's `(modality, identity, 2048)` prototype.  Prototype
  targets are detached and fixed during the epoch.
- MD acts on pre-BN features, grouped by identity.  RGB-NIR, RGB-TIR, and
  NIR-TIR each run both directions of the released five-scale adaptive RBF
  MMD.  The target side is detached in each direction.  Six directional terms
  are divided by three modality pairs and by the number of batch identities.

The three-modality reductions intentionally change the raw numerical scale
relative to upstream two-modality TSKD: SM sums three modality terms, while MD
averages three bidirectional modality-pair terms.  Therefore `lambda_sm=1.0`
and `lambda_md=0.05` retain the method definition fixed in `idea.md`, but are
not claimed to be numerically equivalent to upstream two-modality weights.
Training logs report both raw and weighted SM/MD values so their contribution
can be calibrated from real WHU runs without silently redefining T0/T1/T2.

All active losses propagate through the selected modality stem and the shared
backbone.  Classifier/BNNeck receive gradients only from CE/SI; Triplet, SM,
and MD attach before BNNeck.

## GMM and prototype lifecycle

The three sequential training loaders use validation transforms,
`shuffle=False`, and visit every original training image once.  Their local
indices are also returned by the PKM training dataset, so the GMM confidence
for a sampled item is looked up by its exact original index rather than batch
position or filename.

After epoch 1, three independent two-component GMMs are fitted to min-max
normalized per-sample CE.  The posterior of the lower-mean component is the
confidence.  Prototypes are then initialized as `sum(w_i*f_i)/N`, preserving
the released TSKD denominator.  From epoch 2 onward, the current fixed
prototypes supervise SM; after training, new full-dataset features replace
them for the following epoch.  A prototype is never used before all
identity-modality cells are initialized.

## Important retained and corrected behavior

- Retained: ResNet50, released Non-local placement and one-channel internal
  projection, GeM p=3, shared BNNeck/classifier, L1 SM, joint
  `OriTripletLoss`, and five-scale adaptive RBF MMD.
- Corrected for the specified experiment: three modality stems; stable
  full-dataset statistics instead of the resampled training loader; no zero
  prototype SM; explicit original-index confidence lookup; identity-conditional
  three-pair MD; single-modality inference; WHU same-camera exclusion and
  nine-pair evaluation.
- Reproducibility guards: Nesterov SGD, seed 1234 across T0/T1/T2, isolated
  timestamped run directories, and hard checkpoint checks for experiment,
  loss, model, input, optimizer, sampler, seed, and class-count mismatches.
- Deliberately excluded: UAD ViT, ProCA, GPD, platform branches, pseudo-label
  generation, paired-frame assumptions, and RGB-only channel augmentation.
