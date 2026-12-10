# FedCRKD — Core Method Implementation

Core mechanisms for **FedCRKD: Cross-Role Knowledge Decoupling for
Personalized Federated Learning**.

Repository: https://github.com/Mr-10-L/FedCRKD

## Release scope

This repository provides **RPKR, CGRA, and a minimal integration example**.
It is a partial method release, **not** the complete experimental framework
and does not independently reproduce the paper's benchmark tables or figures.
Baseline implementations, dataset preparation, client partitioning, model
architectures, complete federated training/evaluation, experiment logs, and
checkpoints are not included. No benchmark results are asserted by the example.

## Requirements and quick start

Python 3.9 or newer and PyTorch 2.0 or newer. Install the PyTorch build that
matches your platform; no GPU is needed for the example or unit tests.

```bash
python -m pip install -r requirements.txt
python -m examples.core_usage
python -m unittest discover -s tests -v
```

Run these commands from the repository root. The example uses toy networks
and random synthetic inputs; it does not download or upload data.

## Included files

```text
fedcrkd/losses.py       RPKR and CGRA loss functions
fedcrkd/training.py     Frozen round-start reference and one-batch integration
examples/core_usage.py  Synthetic usage example
tests/test_core.py     Loss, gradient-isolation, and frozen-reference tests
```

## Knowledge-transfer rules

### RPKR: local global model → private model

All samples retain CE and TCKD. The rank of the true class in the local global
model's logits selects the NCKD rule:

- Rank 1: retain full natural NCKD.
- Rank 2: remove the incorrect top-1 class from both non-target distributions,
  renormalize, and weight the conditional KL by the remaining teacher mass.
- Rank >= 3: omit NCKD only; do not omit CE or TCKD.

Non-target ties count ahead of the true class. The private loss is
`mu * CE + (1 - mu) * (TCKD + gamma * refined_NCKD)`.
Defaults are `mu=0.5`, `gamma=2.0`, and temperature `1.0`.

### CGRA: private model and frozen reference → local global model

The local global model receives full-distribution KD from the current private
model and natural NCKD from the frozen round-start global model:

`beta * CE + (1 - beta) * (full_KD + anchor_weight * anchor_NCKD)`.

Defaults are `beta=0.5`, `anchor_weight=0.1`, and temperature `1.0`.
There is no prediction-correctness gate or warm-up on the anchor term.
Natural NCKD includes the teacher's total non-target probability mass.
TCKD plus natural NCKD equals full-distribution KL, up to numerical clamping.
Multiplying private-side NCKD by `gamma=2` does **not** equal standard full KL.

## Integration into a federated trainer

1. At each round start, load the server model into the trainable local global
   model and create a **separate** frozen snapshot with `freeze_round_start`.
   Retain each client's private model across rounds.
2. Keep the snapshot in eval mode and unchanged for the whole round. Create
   it before supervised local training, not after CE or at every mini-batch.
3. Run supervised local training, followed by mutual-learning updates. In the
   paper setting this is one CE epoch and four mutual-learning epochs.
   The synthetic example shows one batch of each stage, not five epochs.
4. `mutual_step` obtains both trainable predictions before either update.
   Each teacher is detached, so each loss updates only its receiving model.
   Use separate model parameters and optimizers for the two trainable models.
5. Upload and aggregate only the updated local global models. The private
   model stays local. Server aggregation and evaluation are deliberately
   outside the scope of this release.

The implementation is intended for ordinary floating-point PyTorch training;
mixed-precision execution has not been validated by this release.

## Attribution and license status

The core was extracted and simplified from the authors' experimental method
implementation. It uses the PyTorch API and vendors no third-party baseline
implementation. The target/non-target KL decomposition follows the standard
knowledge-distillation decomposition; RPKR and CGRA implement the paper's
specific knowledge-processing rules.

A distribution license has not yet been selected by the authors, and no
LICENSE file is included. This is a publicly available source-code release,
not an OSI-licensed open-source release. Please contact the authors about
reuse permissions. A publication citation and archival DOI will be added
if and when available.
