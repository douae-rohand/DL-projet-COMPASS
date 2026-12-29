"""Phase 4 & 5 — Entraînement DistilBERT multi-tâches pour COMPASS (Membre 2).

Architecture : un seul encodeur DistilBERT partagé + 3 têtes de classification
indépendantes (`type` 4 classes, `queue` 10 classes, `priority` 3 classes).

Perte totale pondérée :
    L = w_type * L_type + w_queue * L_queue + w_priority * L_priority

Les poids `--weights` sont paramétrables afin de mener facilement les essais
d'équilibrage de la Phase 5 (ex. `1 1 1`, `1 2 1`, `1 2 1.5`).

Sauvegarde :
- checkpoint : `models/distilbert_multitask[_<tag>].pt` ;
- prédictions de validation par cible au format exact de `docs/formats.md` :
  `results/val_distilbert_multitask_<cible>[_<tag>].csv` ;
- historique CSV, courbes PNG et résumé JSON.

Exemples :
    python src/train_multitask.py --epochs 4 --batch-size 16 --weights 1 1 1 --fp16
    python src/train_multitask.py --epochs 4 --weights 1 2 1 --tag w121 --fp16
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel

try:
    from seed import set_seed
    from tokenize_data import (
        DATA_DIR,
        DEFAULT_MAX_LENGTH,
        ID2LABEL,
        LABEL_CLASSES,
        MODEL_NAME,
        SEED,
        TARGETS,
        CompassDataset,
        build_collator,
        load_split,
        load_tokenizer,
        validate_max_length,
    )
    from train import (
        FIGURES_DIR,
        MODELS_DIR,
        RESULTS_DIR,
        _compute_metrics,
        _resolve_device,
        build_optimizer_and_scheduler,
        compute_task_class_weights,
    )
except ImportError:
    from src.seed import set_seed
    from src.tokenize_data import (
        DATA_DIR,
        DEFAULT_MAX_LENGTH,
        ID2LABEL,
        LABEL_CLASSES,
        MODEL_NAME,
        SEED,
        TARGETS,
        CompassDataset,
        build_collator,
        load_split,
        load_tokenizer,
        validate_max_length,
    )
    from src.train import (
        FIGURES_DIR,
        MODELS_DIR,
        RESULTS_DIR,
        _compute_metrics,
        _resolve_device,
        build_optimizer_and_scheduler,
        compute_task_class_weights,
    )


class MultiTaskDistilBERT(nn.Module):
    """Encodeur DistilBERT partagé + 3 têtes linéaires indépendantes (`type`, `queue`, `priority`)."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        num_labels_map: dict[str, int] | None = None,
        dropout: float = 0.2,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.dropout_rate = dropout
        self.num_labels_map = (
            dict(num_labels_map)
            if num_labels_map is not None
            else {t: len(LABEL_CLASSES[t]) for t in TARGETS}
        )

        if pretrained:
            self.encoder = AutoModel.from_pretrained(model_name)
        else:
            config = AutoConfig.from_pretrained(model_name)
            self.encoder = AutoModel.from_config(config)

        hidden_size = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(dropout)
        # Préfixe 'head_' obligatoire : nn.Module réserve déjà l'attribut/méthode `.type()`.
        self.heads = nn.ModuleDict(
            {f"head_{target}": nn.Linear(hidden_size, n_cls) for target, n_cls in self.num_labels_map.items()}
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = self.dropout(outputs.last_hidden_state[:, 0, :])
        return {target: self.heads[f"head_{target}"](cls_repr) for target in self.num_labels_map}


def make_multitask_loader(
    df: pd.DataFrame,
    tokenizer,
    max_length: int,
    batch_size: int,
    padding: str,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    """Construit un DataLoader multi-tâches avec suivi d'`id`."""
    pad_arg: bool | str = False if padding == "dynamic" else "max_length"
    dataset = CompassDataset(
        df=df,
        tokenizer=tokenizer,
        target=None,
        max_length=max_length,
        padding=pad_arg,
        include_id=True,
        has_labels=True,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=build_collator(tokenizer),
        generator=generator if shuffle else None,
        pin_memory=torch.cuda.is_available(),
    )


def train_one_epoch_multitask(
    model: MultiTaskDistilBERT,
    loader: DataLoader,
    optimizer,
    scheduler,
    criteria: dict[str, nn.Module],
    task_weights: dict[str, float],
    device: torch.device,
    scaler: torch.amp.GradScaler,
    use_amp: bool,
    max_grad_norm: float,
) -> dict[str, float]:
    """Entraîne le modèle multi-tâches sur une epoch et renvoie les pertes moyennes."""
    model.train()
    totals = {"total": 0.0, **{t: 0.0 for t in TARGETS}}
    total_samples = 0

    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = {t: batch["labels"][t].to(device, non_blocking=True) for t in TARGETS}

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            losses = {t: criteria[t](logits[t], labels[t]) for t in TARGETS}
            total_loss = sum(task_weights[t] * losses[t] for t in TARGETS)

        scaler.scale(total_loss).backward()
        if max_grad_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        bs = input_ids.size(0)
        totals["total"] += float(total_loss.item()) * bs
        for t in TARGETS:
            totals[t] += float(losses[t].item()) * bs
        total_samples += bs

    denom = max(total_samples, 1)
    return {k: v / denom for k, v in totals.items()}


@torch.no_grad()
def evaluate_multitask(
    model: MultiTaskDistilBERT,
    loader: DataLoader,
    criteria: dict[str, nn.Module],
    task_weights: dict[str, float],
    device: torch.device,
    use_amp: bool = False,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Évalue les 3 têtes et renvoie les métriques + les 3 DataFrames de prédictions."""
    model.eval()
    total_loss_sum = 0.0
    total_samples = 0

    all_ids: list[np.ndarray] = []
    store_true: dict[str, list[np.ndarray]] = {t: [] for t in TARGETS}
    store_pred: dict[str, list[np.ndarray]] = {t: [] for t in TARGETS}
    store_conf: dict[str, list[np.ndarray]] = {t: [] for t in TARGETS}
    loss_sums: dict[str, float] = {t: 0.0 for t in TARGETS}

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = {t: batch["labels"][t].to(device, non_blocking=True) for t in TARGETS}

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            losses = {t: criteria[t](logits[t], labels[t]) for t in TARGETS}
            total_loss = sum(task_weights[t] * losses[t] for t in TARGETS)

        bs = input_ids.size(0)
        total_loss_sum += float(total_loss.item()) * bs
        total_samples += bs
        all_ids.append(batch["id"].cpu().numpy())

        for t in TARGETS:
            loss_sums[t] += float(losses[t].item()) * bs
            probs = torch.softmax(logits[t].float(), dim=-1)
            conf, preds = torch.max(probs, dim=-1)
            store_true[t].append(labels[t].cpu().numpy())
            store_pred[t].append(preds.cpu().numpy())
            store_conf[t].append(conf.cpu().numpy())

    ids_arr = np.concatenate(all_ids).astype(np.int64)
    denom = max(total_samples, 1)

    metrics: dict[str, Any] = {"loss": total_loss_sum / denom, "per_task": {}}
    preds_map: dict[str, pd.DataFrame] = {}

    f1_list: list[float] = []
    for t in TARGETS:
        yt = np.concatenate(store_true[t])
        yp = np.concatenate(store_pred[t])
        cf = np.concatenate(store_conf[t])
        tm = _compute_metrics(yt, yp)
        tm["loss"] = loss_sums[t] / denom
        metrics["per_task"][t] = tm
        f1_list.append(tm["macro_f1"])

        id_to_label = ID2LABEL[t]
        preds_map[t] = pd.DataFrame({
            "id": ids_arr,
            "y_true": [id_to_label[int(i)] for i in yt],
            "y_pred": [id_to_label[int(i)] for i in yp],
            "confidence": np.round(cf.astype(np.float64), 6),
        })

    metrics["mean_macro_f1"] = float(np.mean(f1_list))
    return metrics, preds_map


def save_multitask_curves(history_df: pd.DataFrame, out_path: Path, title: str) -> None:
    """Trace perte totale (train/val) et Macro-F1 validation (par tâche + moyenne)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = history_df["epoch"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    axes[0].plot(epochs, history_df["train_loss"], marker="o", label="Train loss (pondérée)", color="#2563EB")
    axes[0].plot(epochs, history_df["val_loss"], marker="s", label="Val loss (pondérée)", color="#DC2626")
    axes[0].set_title("Perte totale pondérée")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    colors = {"type": "#0F766E", "queue": "#7C3AED", "priority": "#D97706"}
    for t in TARGETS:
        axes[1].plot(epochs, history_df[f"val_macro_f1_{t}"], marker="o", label=f"{t}", color=colors[t])
    axes[1].plot(
        epochs, history_df["val_mean_macro_f1"],
        marker="D", linewidth=2.2, linestyle="--", color="#111827", label="Moyenne (3 cibles)",
    )
    best_idx = history_df["val_mean_macro_f1"].idxmax()
    best_ep = history_df.loc[best_idx, "epoch"]
    axes[1].axvline(best_ep, color="#DC2626", linestyle=":", label=f"Meilleur (ep. {int(best_ep)})")
    axes[1].set_title("Macro-F1 de validation par cible")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=8.8)

    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_multitask_training(
    args: argparse.Namespace,
    custom_model: MultiTaskDistilBERT | None = None,
) -> dict[str, Any]:
    """Orchestre l'entraînement multi-tâches, early stopping et sauvegarde des livrables."""
    set_seed(args.seed)
    device = _resolve_device(args.device)
    use_amp = bool(args.fp16 and device.type == "cuda")

    w_type, w_queue, w_priority = args.weights
    task_weights = {"type": float(w_type), "queue": float(w_queue), "priority": float(w_priority)}
    if any(w <= 0 for w in task_weights.values()):
        raise ValueError(f"Tous les poids de perte doivent être > 0, reçu : {task_weights}")

    models_dir = Path(args.models_dir)
    results_dir = Path(args.results_dir)
    figures_dir = results_dir / "figures"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_{args.tag}" if args.tag else ""
    run_name = f"distilbert_multitask{suffix}"

    tokenizer = load_tokenizer(args.model_name)
    max_length = validate_max_length(args.max_length, tokenizer)

    df_train = load_split("train", data_dir=args.data_dir)
    df_val = load_split("val", data_dir=args.data_dir)
    if args.max_train_samples is not None:
        print(f"[ATTENTION] Sous-échantillonnage train : {args.max_train_samples} lignes (mode test).")
        df_train = df_train.iloc[: args.max_train_samples].reset_index(drop=True)
    if args.max_val_samples is not None:
        print(f"[ATTENTION] Sous-échantillonnage val : {args.max_val_samples} lignes (mode test).")
        df_val = df_val.iloc[: args.max_val_samples].reset_index(drop=True)

    train_loader = make_multitask_loader(
        df_train, tokenizer, max_length, args.batch_size, args.padding, shuffle=True, seed=args.seed,
    )
    val_loader = make_multitask_loader(
        df_val, tokenizer, max_length, args.eval_batch_size, args.padding, shuffle=False, seed=args.seed,
    )

    model = (
        custom_model
        if custom_model is not None
        else MultiTaskDistilBERT(model_name=args.model_name, dropout=args.dropout, pretrained=True)
    )
    model.to(device)

    criteria: dict[str, nn.Module] = {}
    for t in TARGETS:
        cw = compute_task_class_weights(df_train, t, args.class_weight)
        criteria[t] = nn.CrossEntropyLoss(weight=cw.to(device) if cw is not None else None)

    total_steps = len(train_loader) * args.epochs
    optimizer, scheduler = build_optimizer_and_scheduler(
        model, total_steps=total_steps, lr=args.lr,
        weight_decay=args.weight_decay, warmup_ratio=args.warmup_ratio,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print("=" * 72)
    print(f"Run        : {run_name} (3 têtes : {list(TARGETS)})")
    print(f"Poids      : {task_weights} | class_weight={args.class_weight}")
    print(f"Modèle     : {args.model_name} | max_length={max_length} | padding={args.padding}")
    print(f"Données    : train={len(df_train):,}, val={len(df_val):,}")
    print(f"Device     : {device} | amp_fp16={use_amp} | seed={args.seed}")
    print("=" * 72)

    ckpt_path = models_dir / f"{run_name}.pt"
    best_mean_f1 = -1.0
    best_epoch = 0
    best_metrics: dict[str, Any] = {}
    best_preds: dict[str, pd.DataFrame] | None = None
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        tr_losses = train_one_epoch_multitask(
            model, train_loader, optimizer, scheduler, criteria,
            task_weights, device, scaler, use_amp, args.max_grad_norm,
        )
        val_metrics, val_preds = evaluate_multitask(
            model, val_loader, criteria, task_weights, device, use_amp=use_amp,
        )
        ep_time = time.perf_counter() - ep_t0

        row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(tr_losses["total"], 6),
            "val_loss": round(val_metrics["loss"], 6),
            "val_mean_macro_f1": round(val_metrics["mean_macro_f1"], 6),
            "epoch_time_s": round(ep_time, 2),
        }
        for t in TARGETS:
            row[f"train_loss_{t}"] = round(tr_losses[t], 6)
            row[f"val_loss_{t}"] = round(val_metrics["per_task"][t]["loss"], 6)
            row[f"val_macro_f1_{t}"] = round(val_metrics["per_task"][t]["macro_f1"], 6)
            row[f"val_accuracy_{t}"] = round(val_metrics["per_task"][t]["accuracy"], 6)
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({ep_time:.1f}s) | "
            f"tr_loss={tr_losses['total']:.4f} | val_loss={val_metrics['loss']:.4f} | "
            f"F1 type={val_metrics['per_task']['type']['macro_f1']:.4f} | "
            f"queue={val_metrics['per_task']['queue']['macro_f1']:.4f} | "
            f"priority={val_metrics['per_task']['priority']['macro_f1']:.4f} | "
            f"moy={val_metrics['mean_macro_f1']:.4f}"
        )

        if val_metrics["mean_macro_f1"] > best_mean_f1:
            best_mean_f1 = val_metrics["mean_macro_f1"]
            best_epoch = epoch
            best_metrics = val_metrics
            best_preds = val_preds
            epochs_no_improve = 0
            torch.save(
                {
                    "task_mode": "multitask",
                    "model_name": args.model_name,
                    "targets": list(TARGETS),
                    "label_classes": {t: list(LABEL_CLASSES[t]) for t in TARGETS},
                    "task_weights": task_weights,
                    "max_length": max_length,
                    "dropout": args.dropout,
                    "class_weight": args.class_weight,
                    "seed": args.seed,
                    "best_epoch": best_epoch,
                    "best_val_mean_macro_f1": best_mean_f1,
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            print(f"  -> Nouveau meilleur checkpoint : {ckpt_path} (moy. Macro-F1={best_mean_f1:.4f})")
        else:
            epochs_no_improve += 1
            if args.patience > 0 and epochs_no_improve >= args.patience:
                print(f"  -> Arrêt anticipé à l'epoch {epoch} (patience={args.patience}).")
                break

    total_time = time.perf_counter() - t_start

    # Exports exacts docs/formats.md (1 CSV par cible)
    assert best_preds is not None
    val_pred_paths: dict[str, str] = {}
    for t in TARGETS:
        p = results_dir / f"val_distilbert_multitask_{t}{suffix}.csv"
        best_preds[t].to_csv(p, index=False, encoding="utf-8")
        val_pred_paths[t] = str(p)

    history_path = results_dir / f"history_{run_name}.csv"
    curves_path = figures_dir / f"courbes_{run_name}.png"
    summary_path = results_dir / f"summary_{run_name}.json"

    history_df = pd.DataFrame(history)
    history_df.to_csv(history_path, index=False, encoding="utf-8")
    save_multitask_curves(
        history_df,
        curves_path,
        title=f"COMPASS — {run_name} (weights={w_type}/{w_queue}/{w_priority}, max_len={max_length})",
    )

    summary: dict[str, Any] = {
        "run_name": run_name,
        "task_mode": "multitask",
        "model_name": args.model_name,
        "task_weights": task_weights,
        "max_length": max_length,
        "padding": args.padding,
        "class_weight": args.class_weight,
        "epochs_configured": args.epochs,
        "best_epoch": best_epoch,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "dropout": args.dropout,
        "patience": args.patience,
        "seed": args.seed,
        "device": str(device),
        "fp16": use_amp,
        "n_train": len(df_train),
        "n_val": len(df_val),
        "total_time_s": round(total_time, 2),
        "best_val_mean_macro_f1": round(best_mean_f1, 6),
        "best_val_per_task": {
            t: {k: round(v, 6) for k, v in best_metrics["per_task"][t].items()}
            for t in TARGETS
        },
        "checkpoint": str(ckpt_path),
        "val_predictions": val_pred_paths,
    }

    if args.eval_test:
        df_test = load_split("test", data_dir=args.data_dir)
        test_loader = make_multitask_loader(
            df_test, tokenizer, max_length, args.eval_batch_size, args.padding, shuffle=False, seed=args.seed,
        )
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        test_metrics, test_preds = evaluate_multitask(
            model, test_loader, criteria, task_weights, device, use_amp=use_amp,
        )
        test_pred_paths: dict[str, str] = {}
        for t in TARGETS:
            p = results_dir / f"test_distilbert_multitask_{t}{suffix}.csv"
            test_preds[t].to_csv(p, index=False, encoding="utf-8")
            test_pred_paths[t] = str(p)
        summary["test_mean_macro_f1"] = round(test_metrics["mean_macro_f1"], 6)
        summary["test_per_task"] = {
            t: {k: round(v, 6) for k, v in test_metrics["per_task"][t].items()}
            for t in TARGETS
        }
        summary["test_predictions"] = test_pred_paths
        print(f"[TEST FINAL] moy. Macro-F1={test_metrics['mean_macro_f1']:.4f}")

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nTerminé en {total_time:.1f}s. Meilleur val Macro-F1 moyen : {best_mean_f1:.4f} (epoch {best_epoch}).")
    print(f"Artefacts : {list(val_pred_paths.values())} | {history_path} | {curves_path}")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entraînement DistilBERT multi-tâches (type, queue, priority) pour COMPASS."
    )
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument(
        "--weights", nargs=3, type=float, default=[1.0, 1.0, 1.0],
        metavar=("W_TYPE", "W_QUEUE", "W_PRIORITY"),
        help="Poids des pertes (type, queue, priority).",
    )
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--padding", choices=("dynamic", "max_length"), default="dynamic")
    parser.add_argument("--class-weight", choices=("none", "balanced"), default="none")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    return parser.parse_args(argv)


def main() -> None:
    run_multitask_training(parse_args())


if __name__ == "__main__":
    main()
