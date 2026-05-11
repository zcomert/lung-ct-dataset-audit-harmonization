"""Single-run training core (config × arch × seed)."""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, SequentialLR

from .data import build_manifest, class_weights_from_counts, make_dataloaders
from .metrics import bootstrap_macro_f1, compute_metrics
from .models import build_model, freeze_backbone, unfreeze_all
from .utils import (
    get_config_entry,
    get_logger,
    project_root,
    save_json,
    save_yaml,
    set_global_seed,
)

LOGGER = get_logger("cnn-experiments.train")


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_optimizer_and_scheduler(model: nn.Module, tcfg: dict, steps_per_epoch: int):
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=tcfg["lr"],
        weight_decay=tcfg["weight_decay"],
    )
    warmup_epochs = int(tcfg.get("warmup_epochs", 0))
    max_epochs = int(tcfg["max_epochs"])
    eta_min = float(tcfg.get("eta_min", 1e-6))

    if warmup_epochs > 0:
        warmup_steps = max(1, warmup_epochs * steps_per_epoch)
        cosine_steps = max(1, (max_epochs - warmup_epochs) * steps_per_epoch)
        warmup_sched = LambdaLR(
            optimizer, lr_lambda=lambda step: min(1.0, (step + 1) / warmup_steps)
        )
        cosine_sched = CosineAnnealingLR(optimizer, T_max=cosine_steps, eta_min=eta_min)
        scheduler = SequentialLR(
            optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_steps]
        )
    else:
        scheduler = CosineAnnealingLR(
            optimizer, T_max=max(1, max_epochs * steps_per_epoch), eta_min=eta_min
        )
    return optimizer, scheduler


@torch.no_grad()
def _evaluate(model: nn.Module, loader, device: torch.device, n_classes: int):
    model.eval()
    all_y, all_pred, all_proba = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        proba = torch.softmax(logits, dim=1).cpu().numpy()
        pred = np.argmax(proba, axis=1)
        all_y.append(y.numpy())
        all_pred.append(pred)
        all_proba.append(proba)
    y_true = np.concatenate(all_y) if all_y else np.zeros(0, dtype=np.int64)
    y_pred = np.concatenate(all_pred) if all_pred else np.zeros(0, dtype=np.int64)
    y_proba = np.concatenate(all_proba) if all_proba else np.zeros((0, n_classes))
    return y_true, y_pred, y_proba


def train_one_run(
    config: dict,
    config_id: str,
    arch: str,
    seed: int,
    out_dir: Path,
    max_epochs_override: int | None = None,
    bootstrap_resamples: int | None = None,
) -> dict:
    """Run a single (config × arch × seed) experiment.

    Outputs in out_dir:
        config_used.yaml, training_log.csv, metrics.json,
        predictions_test.csv, model.pt
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_entry = get_config_entry(config, config_id)
    label_space: list[str] = cfg_entry["label_space"]
    tcfg = config["training"]
    if max_epochs_override is not None:
        tcfg = {**tcfg, "max_epochs": int(max_epochs_override)}

    set_global_seed(seed, deterministic=tcfg.get("cudnn_deterministic", True))
    device = _device()

    LOGGER.info("Run start | config=%s arch=%s seed=%s device=%s", config_id, arch, seed, device)
    save_yaml(
        {"config_id": config_id, "arch": arch, "seed": seed, "training": tcfg, "config_entry": cfg_entry},
        out_dir / "config_used.yaml",
    )

    seed_for_manifest = seed if not cfg_entry["use_native_split"] and config_id != "c5" else None
    manifest = build_manifest(config, config_id, seed=seed_for_manifest)
    loaders, label_to_index, class_counts = make_dataloaders(config, manifest, label_space)
    n_classes = len(label_space)

    if class_counts is None or sum(class_counts.values()) == 0:
        raise RuntimeError(f"No training samples for {config_id}/{arch}/{seed}")

    weights = torch.from_numpy(class_weights_from_counts(class_counts, label_space)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    model = build_model(arch, num_classes=n_classes, pretrained=True).to(device)
    head_only_epochs = int(tcfg.get("head_only_epochs", 0))
    if head_only_epochs > 0:
        freeze_backbone(model)

    steps_per_epoch = max(1, len(loaders["train"]))
    optimizer, scheduler = _build_optimizer_and_scheduler(model, tcfg, steps_per_epoch)

    best_metric = -math.inf
    best_state = None
    best_epoch = -1
    patience = int(tcfg.get("early_stop_patience", 8))
    bad_epochs = 0
    log_path = out_dir / "training_log.csv"
    log_handle = open(log_path, "w", newline="", encoding="utf-8")
    log_writer = csv.writer(log_handle)
    log_writer.writerow(["epoch", "phase", "train_loss", "val_macro_f1", "val_accuracy", "lr"])

    t0 = time.time()
    try:
        for epoch in range(int(tcfg["max_epochs"])):
            phase = "head" if epoch < head_only_epochs else "full"
            if epoch == head_only_epochs and head_only_epochs > 0:
                unfreeze_all(model)
                optimizer, scheduler = _build_optimizer_and_scheduler(
                    model, {**tcfg, "warmup_epochs": 0}, steps_per_epoch
                )

            model.train()
            running = 0.0
            n_seen = 0
            for x, y in loaders["train"]:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                scheduler.step()
                running += float(loss.item()) * x.size(0)
                n_seen += x.size(0)
            train_loss = running / max(1, n_seen)

            y_true, y_pred, _ = _evaluate(model, loaders["valid"], device, n_classes)
            val_metrics = compute_metrics(y_true, y_pred, np.zeros((len(y_true), n_classes)), label_space) if len(y_true) else {"macro_f1": 0.0, "accuracy": 0.0}
            val_f1 = val_metrics["macro_f1"]
            val_acc = val_metrics["accuracy"]
            cur_lr = optimizer.param_groups[0]["lr"]
            log_writer.writerow([epoch, phase, f"{train_loss:.6f}", f"{val_f1:.6f}", f"{val_acc:.6f}", f"{cur_lr:.6e}"])
            log_handle.flush()
            LOGGER.info(
                "epoch %2d/%d | %s | train_loss=%.4f | val_macroF1=%.4f | val_acc=%.4f | lr=%.2e",
                epoch + 1, tcfg["max_epochs"], phase, train_loss, val_f1, val_acc, cur_lr
            )

            if val_f1 > best_metric:
                best_metric = val_f1
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    LOGGER.info("Early stop at epoch %d (no val improvement for %d epochs)", epoch + 1, bad_epochs)
                    break
    finally:
        log_handle.close()

    if best_state is not None:
        model.load_state_dict(best_state)
    train_time = time.time() - t0

    y_true, y_pred, y_proba = _evaluate(model, loaders["test"], device, n_classes)
    test_metrics = compute_metrics(y_true, y_pred, y_proba, label_space)

    bs_resamples = bootstrap_resamples if bootstrap_resamples is not None else int(
        config.get("statistics", {}).get("bootstrap_resamples", 1000)
    )
    f1_lo, f1_hi = bootstrap_macro_f1(y_true, y_pred, n_classes, resamples=bs_resamples, seed=seed)
    test_metrics["macro_f1_ci95"] = [f1_lo, f1_hi]
    test_metrics["best_val_macro_f1"] = float(best_metric)
    test_metrics["best_epoch"] = int(best_epoch)
    test_metrics["epochs_used"] = int(best_epoch + 1) if best_epoch >= 0 else 0
    test_metrics["training_time_sec"] = float(train_time)
    test_metrics["config_id"] = config_id
    test_metrics["arch"] = arch
    test_metrics["seed"] = int(seed)
    test_metrics["label_space"] = label_space

    save_json(test_metrics, out_dir / "metrics.json")

    pred_df = pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred,
        **{f"proba_{label_space[i]}": y_proba[:, i] for i in range(n_classes)},
    })
    pred_df.to_csv(out_dir / "predictions_test.csv", index=False)

    torch.save(model.state_dict(), out_dir / "model.pt")
    LOGGER.info(
        "Run done | macroF1=%.4f acc=%.4f auc=%.4f | time=%.1fs",
        test_metrics["macro_f1"], test_metrics["accuracy"], test_metrics["macro_auc"], train_time,
    )
    return test_metrics
