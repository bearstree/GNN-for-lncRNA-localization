#!/usr/bin/env bash
set -e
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
