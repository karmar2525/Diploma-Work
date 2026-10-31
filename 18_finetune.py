import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# on a mac some operations are missing on the gpu, they run on the cpu instead
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import gc
import time

import numpy as np
import pandas as pd

from config import (out_dir, random_seed, esm_model_name, hc50_trim, amp_neg_ratios,
                    mic_active_ugml)
from evaluation import run_classification_task, run_regression_target

# fine-tuning of ESM-2 for the three modules from 17_modules.py
# the cross-validation is the same code as in 17 (same folds, same scores, same columns in the
# results), the only difference is the model: instead of a classifier on frozen embeddings the
# ESM-2 itself is trained, so the two result tables can be put side by side
#
# a test run (a few minutes, also on a laptop):   python 18_finetune.py --dry-run
# the real run (needs a gpu):                      python 18_finetune.py --task all
#
# --mode head   the encoder stays frozen, only the small output layer is trained
# --mode last   the last layers of the encoder are trained too (--last-layers)
# --mode lora   LoRA adapters in the encoder (needs: pip install peft)
# --mode full   all the weights are trained

DRY_RUN_MODEL = "facebook/esm2_t6_8M_UR50D"
DRY_RUN_ROWS = 80    # peptides per task in the test run

# the training time of all the fits, used for the time estimate after a test run
FIT_STATS = {"row_epochs": 0, "seconds": 0.0}


def pick_device(torch):
    # gpu if there is one, then the mac gpu, then the cpu
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_net(model_name, mode, last_layers, lora_r):
    # the tokenizer and the network: ESM-2, average over the residues, one output number
    import torch
    from torch import nn
    from transformers import AutoTokenizer, EsmModel
    from transformers.utils import logging as hf_logging

    # the model is loaded for every fold, the loading report would be printed every time
    hf_logging.set_verbosity_error()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base = EsmModel.from_pretrained(model_name, add_pooling_layer=False)
    hidden_size = base.config.hidden_size

    if mode in ("head", "last", "lora"):
        for p in base.parameters():
            p.requires_grad = False
    if mode == "last":
        for layer in base.encoder.layer[-last_layers:]:
            for p in layer.parameters():
                p.requires_grad = True
        norm = getattr(base.encoder, "emb_layer_norm_after", None)
        if norm is not None:
            for p in norm.parameters():
                p.requires_grad = True
    if mode == "lora":
        from peft import LoraConfig, get_peft_model
        config = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.1,
                            target_modules=["query", "value"], bias="none")
        base = get_peft_model(base, config)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = base
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden_size, 1))

        def forward(self, input_ids, attention_mask):
            hidden = self.encoder(input_ids=input_ids,
                                  attention_mask=attention_mask).last_hidden_state
            # average over the residues only, the same as in 14_embed_esm2.py
            mask = attention_mask.clone()
            lengths = mask.sum(dim=1)
            mask[:, 0] = 0
            mask[torch.arange(len(lengths), device=mask.device), lengths - 1] = 0
            mask = mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            return self.head(pooled).squeeze(-1)

    return tokenizer, Net()


class EsmFineTuner:
    # works like a scikit-learn model (fit, predict_proba, predict), so evaluation.py can use it
    # X is a column with the sequences, task is "classification" or "regression"
    def __init__(self, task, model_name, mode, epochs, lr, head_lr, batch_size,
                 last_layers=2, lora_r=8, verbose=False):
        self.task = task
        self.model_name = model_name
        self.mode = mode
        self.epochs = epochs
        self.lr = lr
        self.head_lr = head_lr
        self.batch_size = batch_size
        self.last_layers = last_layers
        self.lora_r = lora_r
        self.verbose = verbose

    def _batch(self, seqs):
        batch = self.tokenizer(seqs, return_tensors="pt", padding=True)
        return {k: v.to(self.device) for k, v in batch.items()}

    def fit(self, X, y, sample_weight=None):
        import torch

        seqs = [str(s) for s in np.asarray(X).ravel()]
        y = np.asarray(y, dtype=np.float32)
        w = (np.ones(len(y), dtype=np.float32) if sample_weight is None
             else np.asarray(sample_weight, dtype=np.float32))

        self.device = pick_device(torch)
        torch.manual_seed(random_seed)
        # free the memory of the model from the previous fold
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        elif self.device == "mps":
            torch.mps.empty_cache()
        self.tokenizer, self.net = make_net(self.model_name, self.mode,
                                            self.last_layers, self.lora_r)
        self.net.to(self.device)

        # regression: the labels are standardized, the predictions are turned back later
        self.y_mean, self.y_std = 0.0, 1.0
        target = y
        if self.task == "regression":
            self.y_mean = float(y.mean())
            self.y_std = float(y.std()) or 1.0
            target = (y - self.y_mean) / self.y_std

        encoder_params = [p for p in self.net.encoder.parameters() if p.requires_grad]
        groups = [{"params": self.net.head.parameters(), "lr": self.head_lr}]
        if encoder_params:
            groups.append({"params": encoder_params, "lr": self.lr})
        optimizer = torch.optim.AdamW(groups, weight_decay=0.01)

        n = len(seqs)
        total_steps = self.epochs * int(np.ceil(n / self.batch_size))
        # the learning rate goes down linearly to a tenth
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: 1.0 - 0.9 * min(step / max(total_steps, 1), 1.0))

        start = time.time()
        for epoch in range(self.epochs):
            self.net.train()
            order = np.random.RandomState(random_seed + epoch).permutation(n)
            total_loss = 0.0
            for i in range(0, n, self.batch_size):
                idx = order[i:i + self.batch_size]
                out = self.net(**self._batch([seqs[j] for j in idx]))
                t = torch.tensor(target[idx], device=self.device)
                wt = torch.tensor(w[idx], device=self.device)
                if self.task == "classification":
                    loss_each = torch.nn.functional.binary_cross_entropy_with_logits(
                        out, t, reduction="none")
                else:
                    loss_each = (out - t) ** 2
                loss = (loss_each * wt).sum() / wt.sum()

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                total_loss += loss.item() * len(idx)
            if self.verbose:
                print(f"    epoch {epoch + 1}/{self.epochs}, loss {total_loss / n:.4f}")

        FIT_STATS["row_epochs"] += n * self.epochs
        FIT_STATS["seconds"] += time.time() - start
        return self

    def _raw(self, X):
        import torch

        seqs = [str(s) for s in np.asarray(X).ravel()]
        self.net.eval()
        out = np.zeros(len(seqs), dtype=np.float32)
        # sorted by length, so every batch has little padding
        order = np.argsort([len(s) for s in seqs], kind="stable")
        step = self.batch_size * 2
        with torch.no_grad():
            for i in range(0, len(seqs), step):
                idx = order[i:i + step]
                out[idx] = self.net(**self._batch([seqs[j] for j in idx])).float().cpu().numpy()
        return out

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-self._raw(X)))
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        raw = self._raw(X)
        if self.task == "regression":
            return raw * self.y_std + self.y_mean
        return (raw > 0).astype(int)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="fine-tuning of ESM-2 for the three modules")
    parser.add_argument("--task", choices=["amp", "hc50", "candida", "all"], default="all")
    parser.add_argument("--model", default=esm_model_name)
    parser.add_argument("--mode", choices=["head", "last", "lora", "full"], default="last")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-5, help="learning rate of the encoder")
    parser.add_argument("--head-lr", type=float, default=1e-3, help="learning rate of the output layer")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--last-layers", type=int, default=2, help="for --mode last")
    parser.add_argument("--lora-r", type=int, default=8, help="for --mode lora")
    parser.add_argument("--amp-ratio", type=float, default=5, help="negatives per strong amp (1 or 5)")
    parser.add_argument("--hc50-variant", choices=["bounds", "exact"], default="bounds",
                        help="hc50 with the bounds, or the exact values only")
    parser.add_argument("--dry-run", action="store_true",
                        help="a test run: the smallest model, 80 peptides per task, one epoch")
    return parser.parse_args(argv)


def load_task_tables(args):
    # the same rows in the same order as in 17_modules.py, so the folds are the same
    master = pd.read_csv(out_dir / "master_table.csv", low_memory=False)
    dev = master[master["split"] == "dev"]

    if args.amp_ratio not in amp_neg_ratios:
        sys.exit(f"--amp-ratio must be one of {list(amp_neg_ratios)}")

    y_col = "HC50_human_log10" if args.hc50_variant == "bounds" else "HC50_human_exact_log10"
    hc50 = dev[dev[y_col].notna()].reset_index(drop=True)
    if args.hc50_variant == "exact":
        hc50 = hc50.copy()
        hc50["HC50_human_exact_weight"] = np.minimum(
            1.0, np.log1p(hc50["HC50_human_exact_count"]) / np.log1p(20))
        hc50["HC50_human_exact_any_censored"] = 0

    tables = {
        "amp": dev[dev[f"amp_set_1to{args.amp_ratio:g}"] == 1],
        "hc50": hc50,
        "candida": dev[dev["Antifungal_Calbicans"].notna()],
    }
    sizes = {name: len(df) for name, df in tables.items()}

    if args.dry_run:
        tables = {name: df.sample(n=min(DRY_RUN_ROWS, len(df)), random_state=random_seed)
                  .reset_index(drop=True) for name, df in tables.items()}
    return tables, sizes, y_col


def main(argv=None):
    args = parse_args(argv)
    planned_epochs = args.epochs
    if args.dry_run:
        args.model, args.epochs, args.batch_size = DRY_RUN_MODEL, 1, 8

    tag = args.model.split("/")[-1]
    suffix = "_dry_run" if args.dry_run else ""
    print(f"model: {args.model}, mode: {args.mode}, epochs: {args.epochs}, "
          f"batch size: {args.batch_size}, lr: {args.lr:g} (output layer {args.head_lr:g})")

    if args.dry_run:
        try:
            import torch
            print(f"device: {pick_device(torch)}")
        except ImportError:
            print("torch is not installed")

    tables, sizes, y_col = load_task_tables(args)
    tasks = ["amp", "hc50", "candida"] if args.task == "all" else [args.task]
    feature_sets = {"raw sequence": ["sequence"]}
    label = f"ESM-2 fine-tuned ({tag}, {args.mode})"

    def make_estimator(task):
        return EsmFineTuner(task, args.model, args.mode, args.epochs, args.lr, args.head_lr,
                            args.batch_size, args.last_layers, args.lora_r,
                            verbose=args.dry_run)

    # classification: module 1 and module 3
    results = []
    if "amp" in tasks:
        results.append(run_classification_task(
            f"module 1: AMP (MIC <= {mic_active_ugml:g}) vs non-AMP, 1:{args.amp_ratio:g}",
            tables["amp"], "label", feature_sets,
            {label: lambda: make_estimator("classification")}))
    if "candida" in tasks:
        results.append(run_classification_task(
            f"module 3: active against C. albicans (MIC <= {mic_active_ugml:g})",
            tables["candida"], "Antifungal_Calbicans", feature_sets,
            {label: lambda: make_estimator("classification")}))
    if results:
        path = out_dir / f"finetune_classification_results_{tag}_{args.mode}{suffix}.csv"
        pd.concat(results, ignore_index=True).to_csv(path, index=False)
        print(f"\nsaved: {path}")

    # regression: module 2
    if "hc50" in tasks:
        df = tables["hc50"]
        heads = ["HC50_human"] if args.hc50_variant == "bounds" else ["HC50_human_exact"]
        y = df[y_col]
        lo, hi = y.quantile(hc50_trim), y.quantile(1 - hc50_trim)
        ok = ((y >= lo) & (y <= hi)).values
        name = f"HC50 human, {args.hc50_variant}, cut {hc50_trim * 100:g}%"
        print(f"\n##### {name}: {len(df)} peptides, cut {10 ** lo:.1f} to {10 ** hi:.1f} ug/ml")
        rows = run_regression_target(
            name, y_col, df, heads, feature_sets,
            {label: (lambda: make_estimator("regression"), "sample_weight")},
            train_ok=ok, eval_ok=ok)
        for row in rows:
            row["variant"] = args.hc50_variant
            row["cut_per_side"] = hc50_trim
        path = out_dir / f"finetune_hc50_results_{tag}_{args.mode}{suffix}.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"saved: {path}")

    # time estimate after a test run
    if args.dry_run and FIT_STATS["row_epochs"] > 0:
        per_row_epoch = FIT_STATS["seconds"] / FIT_STATS["row_epochs"]
        full_rows = sum(0.8 * sizes[t] * 5 for t in tasks)    # 5 folds, 80% of the rows to train
        minutes = per_row_epoch * full_rows * planned_epochs / 60
        print(f"\ntest run: {per_row_epoch * 1000:.1f} ms per peptide and epoch on this machine "
              f"with {tag}")
        print(f"the full run of the same model on this machine would take about {minutes:.0f} min "
              f"for {planned_epochs} epochs")
        print("a bigger ESM-2 takes proportionally longer (35M about 4 times, 150M about 18 times)"
              ", a gpu is much faster than this machine")


if __name__ == "__main__":
    main()