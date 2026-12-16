# What does self-distillation keep, and what does it lose?

A ResNet-18 trained on Oxford-IIIT Pets teaches a fresh ResNet-18, which teaches the next one, for three generations. Teacher and student have the same size, so any change comes from the copying itself. I trained 64 models to find out when copying helps, when it hurts, and why.

**Short answer:** self-distillation behaves like a filter that keeps what the training data supports. It drops the teacher's errors, but it also drops useful knowledge that the data cannot confirm.

![Accuracy over generations](figures/generations.png)

## Results

| Finding | Evidence |
|---|---|
| Copying improves a teacher trained from scratch | 67.7% → 72.6% by Gen-3 at T = 2 (McNemar p ≈ 1e-16) |
| It drops wrong labels the teacher had memorised | With 20% planted wrong labels: 92.9% → 62.4% and 91.6% → 59.0% still repeated (two seeds), while accuracy on correct labels falls by about 2 points |
| It loses ImageNet knowledge | A pretrained teacher's first copy loses 7.9 ± 0.5 points (3 seeds) |
| The best temperature depends on the teacher | At Gen-1, T = 2 wins for a scratch teacher and T = 10 for a pretrained one |
| A label-smoothed teacher is a poor start | Its chain loses 3.2 ± 0.8 points on noisy images (3 seeds) |

![Planted wrong labels](figures/planted_labels.png)

One early claim did not survive: with a single seed, students looked more robust to noise than their pretrained teacher. Two more seeds did not confirm it, so it was dropped.

## Method

- **Loss:** `(1 − α) · CE + α · T² · KL(teacher ‖ student)`, with α = 0.9 (or 1.0 for no labels) and T in {2, 4, 10}
- **Training:** 100 epochs, SGD, cosine schedule, final epoch only (no model selection on the test set)
- **Metrics:** accuracy on clean and noisy images, teacher–student agreement, repeated mistakes, entropy and calibration error
- **Statistics:** exact McNemar tests with Holm correction, bootstrap 95% ranges, and t-tests over three seeds

## Run it

```bash
pip install -r requirements.txt
jupyter notebook self_distillation.ipynb
```

By default the notebook rebuilds every table and figure from `results/` on a CPU. Set `TRAIN = True` to train all 64 models, at about 15–25 minutes each on a Colab L4 GPU. Finished models are skipped and interrupted ones resume.

| Path | Contents |
|---|---|
| `self_distillation.ipynb` | Training, analysis, tables and figures |
| `results/` | Measured results from the original runs |
| `figures/` | Figures written by the notebook |

## Limitations

This is one dataset and one architecture. Several chains have a single seed. Filtering was tested directly only for wrong labels; for lost ImageNet knowledge it is the explanation that fits the results.

## Context

This was my part of a four-person course project, *Mapping Failure Modes in Knowledge Distillation* (CS 725, IIT Bombay, 2026). This repository covers only the self-distillation study. My teammates worked on the other parts of the project.
