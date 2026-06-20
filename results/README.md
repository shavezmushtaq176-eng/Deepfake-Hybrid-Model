# Results

- `predictions/` — per-split CSVs (`sample_id,y_true,pv,pa`) written by
  `scripts/generate_predictions.py`.
- `tables/` — CSV/JSON outputs of `experiments/*`, one per manuscript table.

These folders start empty. They are populated when you run the pipeline on the
real benchmarks. Committing the prediction CSVs lets others regenerate every
table without a GPU (remove the matching `.gitignore` line to do so).
