# Shortcut-check suite

This folder provides a lightweight **shortcut-check** module for evaluating TCR–pHLA binding prediction models on Hi-TPH held-out sets. It is designed to help developers verify that reported performance is not driven by the unintended TCR-side shortcut (`TCR-rule`: predicting from whether a TCR was seen during training), while keeping the original benchmark splits intact for direct comparison with published results.

The suite currently includes two complementary checks:

## 1. cAUROC evaluation

Scripts to compute **AUROC** and **cAUROC** on the original Hi-TPH evaluation sets. The zero-parameter `TCR-rule` baseline (seen TCR → `0`, unseen TCR → `1`) illustrates the training-visibility shortcut.

- `cAUROC_TCR-rule.ipynb` — zero-parameter `TCR-rule` baseline
- `cAUROC_hitph-models.ipynb` — Hi-TPH PLM checkpoints

**cAUROC** is a pair-weighted within-`Z` AUROC, where `Z=1` if the TCR appears in `train+valid` positives and `Z=0` otherwise.

**Data (`original-dataset`):** Five evaluation replicates from five rounds of negative sampling (`rn0`–`rn4`), stored under `original-dataset/level{1-4}/` as `test_data_fold0_rn{0-4}.csv` and `unseen_data_rn{0-4}.csv`.

## 2. Antigen-shuffled control

Control sets in which each pair's antigen (peptide for Level I; peptide–HLA for Levels II–IV) is replaced with a different antigen randomly sampled from the same split while TCR sequences and labels remain fixed, together with evaluation scripts that report **AUROC**.

- `Ag_shuffled_eval_TCR-rule.ipynb` — `TCR-rule` baseline on antigen-shuffled sets
- `Ag_shuffled_eval_hitph-models.ipynb` — Hi-TPH PLM checkpoints on antigen-shuffled sets

A drop to chance-level AUROC (~0.50) after antigen shuffling indicates that original performance relies on genuine TCR–antigen pairing rather than the TCR-side shortcut.

**Data (`antigen-shuffled-dataset`):** For each file in `original-dataset`, antigens are shuffled while TCR sequences and labels are frozen. Files live under `antigen-shuffled-dataset/level{1-4}/` as `test_data_fold0_rn{0-4}.csv` and `unseen_data_rn{0-4}.csv`.

## Recommendation

When evaluating new methods on Hi-TPH, we recommend reporting these shortcut checks alongside standard metrics so that shortcut-free performance can be verified transparently. This module is designed to be extensible, allowing additional control sets and checks to be added if other potential biases are identified in the future.