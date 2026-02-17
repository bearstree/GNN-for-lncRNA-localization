import os, argparse
import pandas as pd
import torch

from ..utils.seed import seed_everything
from ..data.load_csv import make_subset, list_cell_lines, ID_COL, SEQ_COL
from ..graphs.builders import get_builder, build_vocab_once
from ..graphs.cache import cache_path, save_bundle, load_bundle
from ..graphs.base import GraphBundle
from ..models.factory import make_model
from ..train.cv import run_cv

def build_graphs_for_subset(sub_df, builder_name, k, inexact, builder_kwargs):
    vocab, k2i, rc_map = build_vocab_once(k)
    builder = get_builder(builder_name)

    graphs = []
    for _, r in sub_df.iterrows():
        tid = str(r[ID_COL]); seq = str(r[SEQ_COL]); y = int(r["Class"])
        g = builder(seq, y, tid, k, vocab, k2i, rc_map, inexact=bool(inexact), **builder_kwargs)
        g.num_nodes = int(g.x_attr.size(0))
        if not hasattr(g, "edge_weight"):
            g.edge_weight = torch.ones((g.edge_index.size(1),), dtype=torch.float32)
        graphs.append(g)
    return graphs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--inexact", type=int, default=0)
    ap.add_argument("--build-graphs", type=int, default=1)
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--out-dir", default="outputs/run1")
    ap.add_argument("--graph-types", nargs="+", default=["npmi_rc_gapped","ppmi_window","debruijn_rc","posbin_profile"])
    ap.add_argument("--models", nargs="+", default=["gcn","gat","sage","gin"])
    ap.add_argument("--imbalance", choices=["smote","sampler","pos_weight"], default="smote")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df_tr = pd.read_csv(args.train)
    df_te = pd.read_csv(args.test)
    cell_lines = list_cell_lines(df_tr)

    os.makedirs(args.out_dir, exist_ok=True)

    builder_defaults = {
        "npmi_rc_gapped": dict(g_max=3, rc_band=24),
        "ppmi_window": dict(window=6),
        "debruijn_rc": dict(add_skip2=True, rc_band=24),
        "posbin_profile": dict(n_bins=8, topk=8),
    }

    summary_rows = []

    for cl in cell_lines:
        tr_sub = make_subset(df_tr, cl)
        te_sub = make_subset(df_te, cl)

        for gt in args.graph_types:
            cpath = cache_path(args.cache_dir, cl, gt, args.k, args.inexact)
            if args.build_graphs or (not os.path.exists(cpath)):
                tr_graphs = build_graphs_for_subset(tr_sub, gt, args.k, args.inexact, builder_defaults.get(gt, {}))
                te_graphs = build_graphs_for_subset(te_sub, gt, args.k, args.inexact, builder_defaults.get(gt, {}))
                bundle = GraphBundle(
                    train=tr_graphs,
                    test=te_graphs,
                    train_meta=tr_sub[[ID_COL,"Class"]].copy(),
                    test_meta=te_sub[[ID_COL,"Class"]].copy()
                )
                save_bundle(cpath, bundle)

            bundle = load_bundle(cpath)
            tr_graphs, te_graphs = bundle.train, bundle.test

            for mt in args.models:
                tag = f"{cl}__{gt}__{mt}__k{args.k}__inexact{args.inexact}__imb{args.imbalance}"
                out_dir = os.path.join(args.out_dir, tag)
                os.makedirs(out_dir, exist_ok=True)

                def make_model_fn(in_dim):
                    return make_model(mt, in_dim=in_dim, hidden=128, dropout=0.2)

                oof_prob, test_prob, tr_met, te_met = run_cv(
                    tr_graphs, te_graphs, make_model_fn, device,
                    out_dir=out_dir, epochs=args.epochs, batch_size=args.batch_size,
                    lr=1e-3, weight_decay=1e-4, n_splits=5, seed=args.seed,
                    imbalance=args.imbalance, target_pos_ratio=0.55
                )

                # prediction CSVs (sequence removed)
                tr_pred = bundle.train_meta.copy()
                tr_pred["cell_line"] = cl
                tr_pred["pred_prob"] = oof_prob
                tr_pred["pred_class"]= (oof_prob>=0.5).astype(int)
                tr_pred = tr_pred[[ID_COL,"cell_line","Class","pred_prob","pred_class"]]
                tr_pred.to_csv(os.path.join(out_dir,"train_predictions.csv"), index=False)

                te_pred = bundle.test_meta.copy()
                te_pred["cell_line"] = cl
                te_pred["pred_prob"] = test_prob
                te_pred["pred_class"]= (test_prob>=0.5).astype(int)
                te_pred = te_pred[[ID_COL,"cell_line","Class","pred_prob","pred_class"]]
                te_pred.to_csv(os.path.join(out_dir,"test_predictions.csv"), index=False)

                row = {
                    "cell_line":cl, "graph_type":gt, "model":mt,
                    "k":args.k, "inexact":args.inexact, "imbalance":args.imbalance,
                    "train_acc":tr_met["acc"], "train_auc":tr_met["auc"], "train_f1":tr_met["f1"], "train_mcc":tr_met["mcc"],
                    "test_acc":te_met["acc"], "test_auc":te_met["auc"], "test_f1":te_met["f1"], "test_mcc":te_met["mcc"],
                }
                summary_rows.append(row)
                pd.DataFrame(summary_rows).to_csv(os.path.join(args.out_dir,"summary_4x4.csv"), index=False)

    print("Done. Summary:", os.path.join(args.out_dir, "summary_4x4.csv"))

if __name__ == "__main__":
    main()
