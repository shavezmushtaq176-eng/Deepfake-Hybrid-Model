# Reproduction guide and pre-submission reconciliation

This document maps each manuscript element to the code that produces it, and
lists the specific items you must reconcile so the repository and the paper tell
the same story. A reviewer who opens the repo will check exactly these.

## Manuscript element → code

| Manuscript element | Produced by |
|---|---|
| Video branch (ViT-B/16 over ELA+DCT) | `deepfake_forensics/video_model.py` |
| Audio branch (CNN-LSTM over MFCC+ZCR) | `deepfake_forensics/audio_model.py` |
| Rule-based fusion + ROC threshold derivation | `deepfake_forensics/fusion.py` (`calibrate_thresholds`) |
| Synchronization-aware decision | `deepfake_forensics/synchronization.py` |
| Table 9 (fusion ablation) | `experiments/run_ablation.py` |
| Tables 11 & 16 (cross-dataset) | `experiments/run_cross_dataset.py` |
| Table 17 (significance, CI, McNemar) | `experiments/run_statistics.py` |
| Table 18 (complexity) | `experiments/run_complexity.py` |
| Table 19 (wav2vec comparison) | `experiments/run_wav2vec_comparison.py` |

## Reconcile BEFORE you submit (important)

These are real mismatches between the original prototype code and the revised
manuscript. Each must be closed by **changing the code, the paper, or both** so
they agree. Do not submit while any remain open.

1. **Fusion thresholds.** The paper says the thresholds (0.95/0.6/0.1) are
   *derived from validation ROC analysis*. Run `experiments/run_ablation.py` on
   your real validation predictions; it prints the calibrated thresholds. If they
   are not exactly 0.95/0.6/0.1, change the manuscript to the computed values.
   The original prototype hardcoded them — that contradicts the paper until you
   run the calibration.

2. **ASVspoof edition.** The original audio code targets **ASVspoof 2019** (its
   protocol loader and paths). The paper now says **ASVspoof 5**. These are
   different datasets. Either (a) actually run on ASVspoof 5 and keep the paper
   as is, or (b) state the edition you truly used. Set `audio.asvspoof_edition`
   in `configs/default.yaml` to the real value and make the paper match.

3. **Train/test split.** The paper claims **subject/speaker-level separation**;
   the original split is a random 80/20 stratified split. Implement a
   speaker-disjoint split (group by `speaker_id` / identity) so the code matches
   the claim, or soften the claim.

4. **Numbers in Tables 9, 16, 17, 18, 19.** None of these analyses existed in the
   original prototype. The scripts here compute them, but only once you run them
   on real models/data. Every value in those tables must be the output of the
   corresponding script. If an analysis has not been run, it cannot appear in the
   paper as a completed result.

5. **Trained weights.** They are intentionally gitignored (large). Host them
   (GitHub Release, Zenodo DOI, or Git LFS) and link them, OR commit your
   `results/predictions/*.csv` so reviewers can regenerate every table without a
   GPU. A live, reachable artifact is what Reviewer 2 asked for.

## Suggested commit checklist

- [ ] `python tests/test_logic.py` passes
- [ ] thresholds in the paper == output of `run_ablation.py`
- [ ] ASVspoof edition in code == edition in paper
- [ ] split is speaker-disjoint (or claim softened)
- [ ] every number in Tables 9/11/16/17/18/19 == a script output you can show
- [ ] weights hosted/linked, or predictions committed
