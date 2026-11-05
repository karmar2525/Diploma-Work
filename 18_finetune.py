import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# use cpu fallback for unsupported mac gpu operations
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import gc
import time
import numpy as np
import pandas as pd

from config import (out_dir, random_seed, esm_model_name, hc50_trim, amp_neg_ratios,
                    mic_active_ugml)
from evaluation import run_classification_task, run_regression_target

# fine-tune ESM-2 for the three modules
# same cross-validation as in 17 (folds, scores and columns)
# only the model changes: ESM-2 is trained instead of using frozen embeddings
# results can be compared directly
# without arguments, nothing is trained
# test run: python 18_finetune.py --dry-run
# full run: python 18_finetune.py --task all
# --mode head: train only the output layer
# --mode last: also train the last encoder layers
# --mode lora: use LoRA adapters (requires peft)
# --mode full: train all weights

DRY_RUN_MODEL = "facebook/esm2_t6_8M_UR50D"
DRY_RUN_ROWS = 80    # peptides per task in the test run

# training time used for the estimate
FIT_STATS = {"row_epochs": 0, "seconds": 0.0}

def pick_device(torch):
    # use gpu, mac gpu or cpu
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def make_net(model_name, mode, last_layers, lora_r):
    # ESM-2 encoder with mean pooling and one output
    import torch
    from torch import nn
    from transformers import AutoTokenizer, EsmModel
    from transformers.utils import logging as hf_logging

    # suppress repeated model loading messages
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
            # mean over residues, as in 14_embed_esm2.py
            mask = attention_mask.clone()
            lengths = mask.sum(dim=1)
            mask[:, 0] = 0
            mask[torch.arange(len(lengths), device=mask.device), lengths - 1] = 0
            mask = mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            return self.head(pooled).squeeze(-1)

    return tokenizer, Net()

# training history and fit counts
HISTORY = []
FIT_COUNT = {}

class EsmFineTuner:
    # scikit-learn style model for evaluation.py
    # X contains sequences and group IDs for group holdout
    # task: classification or regression
    # each fit:
    #   model starts from original ESM-2 weights
    #   train on the remaining groups
    #   use held out groups for early stopping and restore the best weights
    #   cross-validation validation groups are never used
    def __init__(self, task, model_name, mode, epochs, lr, head_lr, batch_size,
                 last_layers=2, lora_r=8, val_fraction=0.1, patience=2, seed=random_seed,
                 name="", verbose=False):
        self.task = task
        self.model_name = model_name
        self.mode = mode
        self.epochs = epochs
        self.lr = lr
        self.head_lr = head_lr
        self.batch_size = batch_size
        self.last_layers = last_layers
        self.lora_r = lora_r
        self.val_fraction = val_fraction
        self.patience = patience
        self.seed = seed
        self.name = name
        self.verbose = verbose

    def _batch(self, seqs):
        batch = self.tokenizer(seqs, return_tensors="pt", padding=True)
        return {k: v.to(self.device) for k, v in batch.items()}

    def _raw_seqs(self, seqs):
        import torch

        self.net.eval()
        out = np.zeros(len(seqs), dtype=np.float32)
        # sort by length to reduce padding
        order = np.argsort([len(x) for x in seqs], kind="stable")
        step = self.batch_size * 2
        with torch.no_grad():
            for i in range(0, len(seqs), step):
                idx = order[i:i + step]
                out[idx] = self.net(**self._batch([seqs[j] for j in idx])).float().cpu().numpy()
        return out

    def _loss(self, raw, target, weight):
        # training loss on held out data
        if self.task == "classification":
            each = np.maximum(raw, 0) - raw * target + np.log1p(np.exp(-np.abs(raw)))
        else:
            each = (raw - target) ** 2
        return float((each * weight).sum() / weight.sum())

    def _trainable_state(self):
        return {n: p.detach().cpu().clone() for n, p in self.net.named_parameters() if p.requires_grad}

    def _restore(self, state):
        import torch

        params = dict(self.net.named_parameters())
        with torch.no_grad():
            for n, value in state.items():
                params[n].copy_(value.to(params[n].device))

    def fit(self, X, y, sample_weight=None):
        import torch
        from sklearn.model_selection import GroupShuffleSplit

        X = np.asarray(X, dtype=object)
        all_seqs = [str(x) for x in X[:, 0]]
        all_groups = np.array([str(g) for g in X[:, 1]])
        y = np.asarray(y, dtype=np.float32)
        w = (np.ones(len(y), dtype=np.float32) if sample_weight is None
             else np.asarray(sample_weight, dtype=np.float32))

        # split training groups into train and held out sets
        everything = np.arange(len(all_seqs))
        if self.val_fraction > 0 and len(set(all_groups)) >= 10:
            train_idx, val_idx = next(GroupShuffleSplit(
                n_splits=1, test_size=self.val_fraction, random_state=self.seed
            ).split(everything, groups=all_groups))
        else:
            train_idx, val_idx = everything, np.array([], dtype=int)
        seqs = [all_seqs[i] for i in train_idx]
        val_seqs = [all_seqs[i] for i in val_idx]

        self.device = pick_device(torch)
        torch.manual_seed(self.seed)
        # free the previous fold's model
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        elif self.device == "mps":
            torch.mps.empty_cache()
        self.tokenizer, self.net = make_net(self.model_name, self.mode,
                                            self.last_layers, self.lora_r)
        self.net.to(self.device)

        # standardize regression labels using training data only
        self.y_mean, self.y_std = 0.0, 1.0
        target = y
        if self.task == "regression":
            self.y_mean = float(y[train_idx].mean())
            self.y_std = float(y[train_idx].std()) or 1.0
            target = (y - self.y_mean) / self.y_std
        train_target, train_w = target[train_idx], w[train_idx]
        val_target, val_w = target[val_idx], w[val_idx]

        encoder_params = [p for p in self.net.encoder.parameters() if p.requires_grad]
        groups = [{"params": self.net.head.parameters(), "lr": self.head_lr}]
        if encoder_params:
            groups.append({"params": encoder_params, "lr": self.lr})
        optimizer = torch.optim.AdamW(groups, weight_decay=0.01)

        n = len(seqs)
        total_steps = self.epochs * int(np.ceil(n / self.batch_size))
        # linearly reduce the learning rate to 10%
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: 1.0 - 0.9 * min(step / max(total_steps, 1), 1.0))

        FIT_COUNT[self.name] = FIT_COUNT.get(self.name, 0) + 1
        fit_no = FIT_COUNT[self.name]
        best_loss, best_epoch, best_state, waited = np.inf, 0, None, 0
        start = time.time()
        epochs_run = 0
        for epoch in range(self.epochs):
            self.net.train()
            order = np.random.RandomState(self.seed + epoch).permutation(n)
            total_loss = 0.0
            for i in range(0, n, self.batch_size):
                idx = order[i:i + self.batch_size]
                out = self.net(**self._batch([seqs[j] for j in idx]))
                t = torch.tensor(train_target[idx], device=self.device)
                wt = torch.tensor(train_w[idx], device=self.device)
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
            epochs_run = epoch + 1
            train_loss = total_loss / n

            val_loss = np.nan
            if len(val_seqs):
                val_loss = self._loss(self._raw_seqs(val_seqs), val_target, val_w)
                if val_loss < best_loss:
                    best_loss, best_epoch, waited = val_loss, epoch + 1, 0
                    best_state = self._trainable_state()
                else:
                    waited += 1
            else:
                best_epoch = epoch + 1

            HISTORY.append({"task": self.name, "fit": fit_no, "epoch": epoch + 1,
                            "train_loss": train_loss, "val_loss": val_loss,
                            "train_peptides": n, "val_peptides": len(val_seqs)})
            if self.verbose:
                print(f"    epoch {epoch + 1}/{self.epochs}, train loss {train_loss:.4f}, "
                      f"held out loss {val_loss:.4f}")
            if len(val_seqs) and waited >= self.patience:
                if self.verbose:
                    print(f"    stopped, the held out loss did not improve for {self.patience} epochs")
                break

        # use weights from the best held out epoch
        if best_state is not None:
            self._restore(best_state)
            if self.verbose:
                # verify restored weights
                after = self._loss(self._raw_seqs(val_seqs), val_target, val_w)
                print(f"    restored the weights of epoch {best_epoch}, held out loss {after:.4f} "
                      f"(the best one was {best_loss:.4f})")
        self.best_epoch = best_epoch

        FIT_STATS["row_epochs"] += n * epochs_run
        FIT_STATS["seconds"] += time.time() - start
        return self

    def _raw(self, X):
        seqs = [str(x) for x in np.asarray(X, dtype=object)[:, 0]]
        return self._raw_seqs(seqs)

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
    parser.add_argument("--task", choices=["amp", "hc50", "candida", "all"], default=None,
                        help="what to train, there is no default so a click on the run button trains nothing")
    parser.add_argument("--model", default=esm_model_name)
    parser.add_argument("--mode", choices=["head", "last", "lora", "full"], default="last")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-5, help="learning rate of the encoder")
    parser.add_argument("--head-lr", type=float, default=1e-3, help="learning rate of the output layer")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-fraction", type=float, default=0.1,
                        help="share of the training groups held out in every fit, it chooses the best epoch "
                             "(0 = no held out part, all the epochs are used)")
    parser.add_argument("--patience", type=int, default=2,
                        help="the training stops when the held out loss does not improve for this many epochs")
    parser.add_argument("--seed", type=int, default=random_seed, help="seed of the training")
    parser.add_argument("--last-layers", type=int, default=2, help="for --mode last")
    parser.add_argument("--lora-r", type=int, default=8, help="for --mode lora")
    parser.add_argument("--amp-ratio", type=float, default=amp_neg_ratios[0],
                        help="negatives per strong amp, one of amp_neg_ratios in config.py")
    parser.add_argument("--hc50-variant", choices=["bounds", "exact"], default="bounds",
                        help="hc50 with the bounds, or the exact values only")
    parser.add_argument("--dry-run", action="store_true",
                        help="a test run: the smallest model, 80 peptides per task, one epoch")
    parser.add_argument("--dry-run-epochs", type=int, default=1,
                        help="epochs of the test run, e.g. 4 with --patience 1 checks the early stopping")
    return parser.parse_args(argv)


def load_task_tables(args):
    # keep row order so folds match 17_modules.py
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
    if args.task is None and not args.dry_run:
        sys.exit("nothing to do. Choose what to train, e.g. --task hc50 (or amp, candida, all),\n"
                 "or run a short test with --dry-run (the smallest model, a few minutes, also on a laptop)")
    planned_epochs = args.epochs
    if args.dry_run:
        args.model, args.epochs, args.batch_size = DRY_RUN_MODEL, args.dry_run_epochs, 8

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
    tasks = ["amp", "hc50", "candida"] if args.task in (None, "all") else [args.task]
    # group IDs are used only for held out group splitting
    feature_sets = {"raw sequence": ["sequence", "group_id"]}
    label = f"ESM-2 fine-tuned ({tag}, {args.mode})"

    def make_estimator(task, name):
        return EsmFineTuner(task, args.model, args.mode, args.epochs, args.lr, args.head_lr,
                            args.batch_size, args.last_layers, args.lora_r,
                            val_fraction=args.val_fraction, patience=args.patience, seed=args.seed,
                            name=name, verbose=args.dry_run)

    # save run settings with each result
    settings = {"esm_model": args.model, "mode": args.mode, "epochs_max": args.epochs,
                "batch_size": args.batch_size, "lr": args.lr, "head_lr": args.head_lr,
                "val_fraction": args.val_fraction, "patience": args.patience, "seed": args.seed,
                "last_layers": args.last_layers, "lora_r": args.lora_r}

    # classification: modules 1 and 3
    results = []
    if "amp" in tasks:
        results.append(run_classification_task(
            f"module 1: AMP (MIC <= {mic_active_ugml:g}) vs non-AMP, 1:{args.amp_ratio:g}",
            tables["amp"], "label", feature_sets,
            {label: lambda: make_estimator("classification", "AMP")}))
    if "candida" in tasks:
        results.append(run_classification_task(
            f"module 3: active against C. albicans (MIC <= {mic_active_ugml:g})",
            tables["candida"], "Antifungal_Calbicans", feature_sets,
            {label: lambda: make_estimator("classification", "Candida")}))
    if results:
        path = out_dir / f"finetune_classification_results_{tag}_{args.mode}{suffix}.csv"
        pd.concat(results, ignore_index=True).assign(**settings).to_csv(path, index=False)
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
            {label: (lambda: make_estimator("regression", "HC50"), "sample_weight")},
            train_ok=ok, eval_ok=ok)
        for row in rows:
            row["variant"] = args.hc50_variant
            row["cut_per_side"] = hc50_trim
            row.update(settings)
        path = out_dir / f"finetune_hc50_results_{tag}_{args.mode}{suffix}.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"saved: {path}")

    # training loss curves
    if HISTORY:
        curves = pd.DataFrame(HISTORY).assign(**settings)
        path = out_dir / f"finetune_curves_{tag}_{args.mode}{suffix}.csv"
        curves.to_csv(path, index=False)
        print(f"saved: {path}")
        for name, part in curves.groupby("task"):
            last = part.sort_values("epoch").groupby("fit").tail(1)
            best = part.loc[part.groupby("fit")["val_loss"].idxmin()] if part["val_loss"].notna().any() else last
            print(f"{name}: {part['fit'].nunique()} fits, the best epoch was {best['epoch'].mean():.1f} on average "
                  f"(of at most {args.epochs}), {len(part)} epochs trained")

    # estimate full run time after a test run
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