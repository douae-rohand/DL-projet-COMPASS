"""Phase 4 — Script commun d'entraînement DistilBERT mono-tâche (COMPASS, Membre 2).

Permet d'affiner DistilBERT sur l'une des trois cibles (`type`, `queue`, `priority`)
à partir des partitions figées `data/train.csv` et `data/val.csv` :
- réutilise `src/seed.py` et `src/tokenize_data.py` (zéro duplication) ;
- optimiseur AdamW, warmup linéaire, clipping de gradient ;
- pondération des classes optionnelle (`--class-weight balanced`, Phase 5 M1) ;
- `max_length` paramétrable (Phase 5 M3) et padding dynamique par batch ;
- arrêt anticipé (*early stopping*) sur le **Macro-F1 de validation** ;
- support automatique GPU (`--fp16` sur CUDA) et CPU ;
- sauvegarde du meilleur checkpoint (`models/`), des prédictions de validation
  au format exact de `docs/formats.md` (`id,y_true,y_pred,confidence`), de
  l'historique CSV, des courbes PNG et d'un résumé JSON.

Le jeu `data/test.csv` n'est **jamais** utilisé pour choisir le modèle ni les
hyperparamètres ; son évaluation n'a lieu que si `--eval-test` est explicitement
passé (Phase 6).

Exemples :
    python src/train.py --target type --epochs 4 --batch-size 16 --max-length 128 --fp16
    python src/train.py --target queue --class-weight balanced --epochs 4 --fp16
    python src/train.py --target priority --max-length 256 --epochs 4 --fp16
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
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_class_weight
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, get_linear_schedule_with_warmup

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
        encode_labels,
        load_split,
        load_tokenizer,
        validate_max_length,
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
        encode_labels,
        load_split,
        load_tokenizer,
        validate_max_length,
    )

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


class DistilBertClassifier(nn.Module):
    """Encodeur Transformer pré-entraîné + représentation `[CLS]` + tête linéaire."""

    def __init__(
        self,
        model_name: str,
        num_labels: int,
        dropout: float = 0.2,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.num_labels = num_labels
        self.dropout_rate = dropout

        if pretrained:
            self.encoder = AutoModel.from_pretrained(model_name)
        else:
            config = AutoConfig.from_pretrained(model_name)
            self.encoder = AutoModel.from_config(config)

        hidden_size = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = outputs.last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(cls_repr))


def _resolve_device(device_arg: str) -> torch.device:
    """Choisit le device PyTorch (`auto`, `cuda` ou `cpu`)."""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA demandé mais aucun GPU n'est disponible.")
    return device


def compute_task_class_weights(
    df_train: pd.DataFrame,
    target: str,
    mode: str = "none",
) -> torch.Tensor | None:
    """Calcule les poids de classes uniquement sur `train.csv`."""
    if mode == "none":
        return None
    if mode != "balanced":
        raise ValueError(f"Mode class-weight inconnu : {mode!r} (choix : 'none', 'balanced').")

    y_train = encode_labels(df_train[target].tolist(), target)
    num_classes = len(LABEL_CLASSES[target])
    present_classes = np.unique(y_train)
    weights = np.ones(num_classes, dtype=np.float32)
    computed = compute_class_weight(
        class_weight="balanced",
        classes=present_classes,
        y=y_train,
    )
    for cls_id, w in zip(present_classes, computed):
        weights[int(cls_id)] = float(w)
    return torch.tensor(weights, dtype=torch.float32)


def build_optimizer_and_scheduler(
    model: nn.Module,
    total_steps: int,
    lr: float,
    weight_decay: float,
    warmup_ratio: float,
):
    """Configure AdamW (sans weight decay sur biais / LayerNorm) + warmup linéaire."""
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm.weight", "layer_norm.bias")
    grouped_params = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(grouped_params, lr=lr)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max(total_steps, 1),
    )
    return optimizer, scheduler


def make_loader(
    df: pd.DataFrame,
    tokenizer,
    target: str,
    max_length: int,
    batch_size: int,
    padding: str,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    """Construit un DataLoader PyTorch mono-tâche avec suivi d'`id`."""
    pad_arg: bool | str = False if padding == "dynamic" else "max_length"
    dataset = CompassDataset(
        df=df,
        tokenizer=tokenizer,
        target=target,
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


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calcule accuracy, precision/recall/F1 macro et F1 pondéré."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    target: str,
    use_amp: bool = False,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Évalue le modèle et renvoie `(métriques, DataFrame prédictions formats.md)`."""
    model.eval()
    total_loss = 0.0
    total_samples = 0

    all_ids: list[np.ndarray] = []
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    all_conf: list[np.ndarray] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(logits, labels)

        probs = torch.softmax(logits.float(), dim=-1)
        conf, preds = torch.max(probs, dim=-1)

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

        all_ids.append(batch["id"].cpu().numpy())
        all_true.append(labels.cpu().numpy())
        all_pred.append(preds.cpu().numpy())
        all_conf.append(conf.cpu().numpy())

    ids_arr = np.concatenate(all_ids)
    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    conf_arr = np.concatenate(all_conf)

    metrics = _compute_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / max(total_samples, 1)

    id_to_label = ID2LABEL[target]
    preds_df = pd.DataFrame({
        "id": ids_arr.astype(np.int64),
        "y_true": [id_to_label[int(i)] for i in y_true],
        "y_pred": [id_to_label[int(i)] for i in y_pred],
        "confidence": np.round(conf_arr.astype(np.float64), 6),
    })
    return metrics, preds_df


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: AdamW,
    scheduler,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    use_amp: bool,
    max_grad_norm: float,
) -> float:
    """Exécute une epoch d'entraînement et renvoie la perte moyenne."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        if max_grad_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

    return total_loss / max(total_samples, 1)


def save_learning_curves(history_df: pd.DataFrame, out_path: Path, title: str) -> None:
    """Sauvegarde les courbes perte (train/val) et Macro-F1 (val) par epoch."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = history_df["epoch"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(epochs, history_df["train_loss"], marker="o", label="Train loss", color="#2563EB")
    axes[0].plot(epochs, history_df["val_loss"], marker="s", label="Val loss", color="#DC2626")
    axes[0].set_title("Évolution de la perte")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].plot(epochs, history_df["val_macro_f1"], marker="o", label="Val Macro-F1", color="#0F766E")
    axes[1].plot(epochs, history_df["val_accuracy"], marker="^", linestyle="--", label="Val Accuracy", color="#64748B")
    best_idx = history_df["val_macro_f1"].idxmax()
    best_ep = history_df.loc[best_idx, "epoch"]
    best_f1 = history_df.loc[best_idx, "val_macro_f1"]
    axes[1].axvline(best_ep, color="#D97706", linestyle=":", label=f"Meilleur (ep. {int(best_ep)} : {best_f1:.4f})")
    axes[1].set_title("Métriques de validation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_training(args: argparse.Namespace, custom_model: nn.Module | None = None) -> dict[str, Any]:
    """Orchestre entraînement, early stopping sur val Macro-F1 et sauvegarde des artefacts."""
    set_seed(args.seed)
    device = _resolve_device(args.device)
    use_amp = bool(args.fp16 and device.type == "cuda")

    models_dir = Path(args.models_dir)
    results_dir = Path(args.results_dir)
    figures_dir = results_dir / "figures"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_{args.tag}" if args.tag else ""
    run_name = f"distilbert_{args.target}{suffix}"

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

    train_loader = make_loader(
        df_train, tokenizer, args.target, max_length, args.batch_size,
        padding=args.padding, shuffle=True, seed=args.seed,
    )
    val_loader = make_loader(
        df_val, tokenizer, args.target, max_length, args.eval_batch_size,
        padding=args.padding, shuffle=False, seed=args.seed,
    )

    num_labels = len(LABEL_CLASSES[args.target])
    model = (
        custom_model
        if custom_model is not None
        else DistilBertClassifier(
            model_name=args.model_name,
            num_labels=num_labels,
            dropout=args.dropout,
            pretrained=True,
        )
    )
    model.to(device)

    class_weights = compute_task_class_weights(df_train, args.target, args.class_weight)
    if class_weights is not None:
        class_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    total_steps = len(train_loader) * args.epochs
    optimizer, scheduler = build_optimizer_and_scheduler(
        model, total_steps=total_steps, lr=args.lr,
        weight_decay=args.weight_decay, warmup_ratio=args.warmup_ratio,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print("=" * 72)
    print(f"Run        : {run_name} | target={args.target} ({num_labels} classes)")
    print(f"Modèle     : {args.model_name} | max_length={max_length} | padding={args.padding}")
    print(f"Données    : train={len(df_train):,}, val={len(df_val):,}")
    print(f"Hyperparam : epochs={args.epochs}, bs={args.batch_size}, lr={args.lr}, "
          f"wd={args.weight_decay}, warmup={args.warmup_ratio}, dropout={args.dropout}, "
          f"class_weight={args.class_weight}, patience={args.patience}, seed={args.seed}")
    print(f"Device     : {device} | amp_fp16={use_amp}")
    print("=" * 72)

    ckpt_path = models_dir / f"{run_name}.pt"
    best_f1 = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, float] = {}
    best_val_preds: pd.DataFrame | None = None
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion,
            device, scaler, use_amp, args.max_grad_norm,
        )
        val_metrics, val_preds = evaluate_model(
            model, val_loader, criterion, device, args.target, use_amp=use_amp,
        )
        ep_time = time.perf_counter() - ep_t0
        current_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_metrics["loss"], 6),
            "val_accuracy": round(val_metrics["accuracy"], 6),
            "val_precision_macro": round(val_metrics["precision_macro"], 6),
            "val_recall_macro": round(val_metrics["recall_macro"], 6),
            "val_macro_f1": round(val_metrics["macro_f1"], 6),
            "val_weighted_f1": round(val_metrics["weighted_f1"], 6),
            "lr": float(current_lr),
            "epoch_time_s": round(ep_time, 2),
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({ep_time:.1f}s) | "
            f"train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_val_preds = val_preds
            epochs_no_improve = 0
            torch.save(
                {
                    "task_mode": "single",
                    "target": args.target,
                    "model_name": args.model_name,
                    "label_classes": list(LABEL_CLASSES[args.target]),
                    "max_length": max_length,
                    "dropout": args.dropout,
                    "class_weight": args.class_weight,
                    "seed": args.seed,
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_f1,
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            print(f"  -> Nouveau meilleur checkpoint sauvegardé : {ckpt_path} (Macro-F1={best_f1:.4f})")
        else:
            epochs_no_improve += 1
            if args.patience > 0 and epochs_no_improve >= args.patience:
                print(f"  -> Arrêt anticipé déclenché à l'epoch {epoch} (patience={args.patience}).")
                break

    total_time = time.perf_counter() - t_start

    # Sauvegarde des artefacts de validation (format exact docs/formats.md)
    val_preds_path = results_dir / f"val_{run_name}.csv"
    history_path = results_dir / f"history_{run_name}.csv"
    curves_path = figures_dir / f"courbes_{run_name}.png"
    summary_path = results_dir / f"summary_{run_name}.json"

    assert best_val_preds is not None
    best_val_preds.to_csv(val_preds_path, index=False, encoding="utf-8")

    history_df = pd.DataFrame(history)
    history_df.to_csv(history_path, index=False, encoding="utf-8")
    save_learning_curves(
        history_df,
        curves_path,
        title=f"COMPASS — {run_name} (max_length={max_length}, class_weight={args.class_weight})",
    )

    summary: dict[str, Any] = {
        "run_name": run_name,
        "task_mode": "single",
        "target": args.target,
        "model_name": args.model_name,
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
        "best_val_metrics": {k: round(v, 6) for k, v in best_val_metrics.items()},
        "checkpoint": str(ckpt_path),
        "val_predictions": str(val_preds_path),
    }

    # Évaluation test optionnelle (Phase 6 UNIQUEMENT)
    if args.eval_test:
        df_test = load_split("test", data_dir=args.data_dir)
        test_loader = make_loader(
            df_test, tokenizer, args.target, max_length, args.eval_batch_size,
            padding=args.padding, shuffle=False, seed=args.seed,
        )
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        test_metrics, test_preds = evaluate_model(
            model, test_loader, criterion, device, args.target, use_amp=use_amp,
        )
        test_preds_path = results_dir / f"test_{run_name}.csv"
        test_preds.to_csv(test_preds_path, index=False, encoding="utf-8")
        summary["test_metrics"] = {k: round(v, 6) for k, v in test_metrics.items()}
        summary["test_predictions"] = str(test_preds_path)
        print(
            f"[TEST FINAL] acc={test_metrics['accuracy']:.4f} | "
            f"macro_f1={test_metrics['macro_f1']:.4f} -> {test_preds_path}"
        )

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nTerminé en {total_time:.1f}s. Meilleur val Macro-F1 : {best_f1:.4f} (epoch {best_epoch}).")
    print(f"Artefacts : {val_preds_path} | {history_path} | {curves_path} | {summary_path}")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entraînement commun DistilBERT mono-tâche pour COMPASS."
    )
    parser.add_argument("--target", required=True, choices=TARGETS, help="Cible à prédire.")
    parser.add_argument("--model-name", default=MODEL_NAME, help="Modèle Hugging Face.")
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH, help="Longueur max en tokens.")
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
    parser.add_argument("--patience", type=int, default=2, help="Patience early stopping (0 = désactivé).")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--fp16", action="store_true", help="Active la précision mixte sur GPU CUDA.")
    parser.add_argument("--tag", default="", help="Suffixe optionnel pour ne pas écraser un autre run.")
    parser.add_argument("--eval-test", action="store_true", help="Évalue aussi test.csv (Phase 6 uniquement).")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Limite train (debug CPU uniquement).")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Limite val (debug CPU uniquement).")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    return parser.parse_args(argv)


def main() -> None:
    run_training(parse_args())


if __name__ == "__main__":
    main()
