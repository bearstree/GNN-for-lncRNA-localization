# lncRNA localization — 4 graph types × 4 GNN models (PyG)

Command-line version of the notebook pipeline.

## Run
```bash
python -m src.cli.run_4x4 \
  --train data/Train_file.csv \
  --test data/test_file.csv \
  --k 5 \
  --graph-types npmi_rc_gapped ppmi_window debruijn_rc posbin_profile \
  --models gcn gat sage gin \
  --imbalance smote \
  --inexact 0 \
  --build-graphs 1 \
  --cache-dir cache \
  --out-dir outputs/run1
```

Outputs:
- `cache/`: graph bundles (`.pt`) built once per cell line / graph type / k / inexact.
- `outputs/run1/`: per-setting metrics + prediction CSVs + learning curves.
