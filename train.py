# full_train_code.py

import os
import json
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb

from model import VGG, make_layers, cfg_vgg6
from data_loader import get_loaders

# ----------------------------
# Reproducibility & device
# ----------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
DATA_ROOT = "./data"
CIFAR_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR_STD = [0.2023, 0.1994, 0.2010]
SWEEP_TRIALS = 20
# ----------------------------
# Train / eval helpers
# ----------------------------
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        _, preds = outputs.max(1)
        total_correct += preds.eq(labels).sum().item()
        total_examples += labels.size(0)
    avg_loss = total_loss / len(loader)
    acc = total_correct / total_examples
    return avg_loss, acc

def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            total_loss += float(loss.item())
            _, preds = outputs.max(1)
            total_correct += preds.eq(labels).sum().item()
            total_examples += labels.size(0)
    avg_loss = total_loss / len(loader)
    acc = total_correct / total_examples
    return avg_loss, acc

# ----------------------------
# W&B Bayesian sweep config
# ----------------------------
sweep_config = {
    "method": "bayes",
    "metric": {"name": "val_accuracy", "goal": "maximize"},
    "parameters": {
        "activation": {"values": ["relu", "silu", "gelu", "sigmoid", "tanh"]},
        "optimizer": {"values": ["adam", "sgd", "rmsprop", "nesterov", "adagrad", "nadam"]},
        "batch_size": {"values": [64, 128]},
        "learning_rate": {"min": 1e-4, "max": 1e-2},
        "epochs": {"values": [20, 30, 50]},
        "crop_padding": {"values": [8]},
        "use_autoaugment": {"values": [False, True]},
        "n_holes": {"values": [0, 2]},
        "cutout_length": {"values": [0, 8]},
        "normalize_mean": {"distribution": "categorical", "values": [[0.4914, 0.4822, 0.4465]]},
        "normalize_std": {"distribution": "categorical", "values": [[0.2023, 0.1994, 0.2010]]}
    }
}

# ----------------------------
# Sweep training function
# ----------------------------
def sweep_train():
    run = wandb.init()
    cfg = run.config

    train_loader, val_loader, _ = get_loaders(cfg)
    model = VGG(make_layers(cfg_vgg6, activation=cfg.activation, batch_norm=True)).to(device)

    opt_args = {"lr": cfg.learning_rate, "weight_decay": 5e-4}
    optimizer = {
        "adam": torch.optim.Adam,
        "sgd": lambda p, **kw: torch.optim.SGD(p, momentum=0.9, **kw),
        "rmsprop": torch.optim.RMSprop,
        "nesterov": lambda p, **kw: torch.optim.SGD(p, momentum=0.9, nesterov=True, **kw),
        "adagrad": torch.optim.Adagrad,
        "nadam": torch.optim.NAdam
    }[cfg.optimizer](model.parameters(), **opt_args)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    for epoch in range(cfg.epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        scheduler.step()
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "lr": scheduler.get_last_lr()[0],
            "batch_size": cfg.batch_size,
            "activation": cfg.activation,
            "optimizer": cfg.optimizer
        })
        best_val_acc = max(best_val_acc, val_acc)

    run.summary["final_val_accuracy"] = best_val_acc
    run.finish()

# ----------------------------
# Top-level control
# ----------------------------
if __name__ == "__main__":
    sweep_id = wandb.sweep(sweep_config, project="cifar10-vgg6-assignment")
    wandb.agent(sweep_id, function=sweep_train, count=SWEEP_TRIALS)

    api = wandb.Api()
    runs = api.runs("cifar10-vgg6-assignment")

    best_val = -1.0
    best_run = None

    for r in runs:
        val = None
        try:
            val = r.summary.get("final_val_accuracy")
            if isinstance(val, (list, dict)):
                val = None
        except Exception:
            val = None

        if val is None:
            try:
                history = r.history(keys=["val_accuracy"], pandas=False)
                vals = [h.get("val_accuracy") for h in history if h.get("val_accuracy") is not None]
                if vals:
                    val = max(vals)
            except Exception:
                val = None

        if isinstance(val, (int, float)) and not np.isnan(val):
            if val > best_val:
                best_val = val
                best_run = r

    if best_run is None:
        raise RuntimeError("Could not determine best run from W&B.")

    print(f"Best run id: {best_run.id} with val_accuracy={best_val:.4f}")
    # Parse the JSON string
    raw_config = json.loads(best_run.config)

    # Flatten the config: extract only the .value from each key
    best_cfg = {k: v["value"] for k, v in raw_config.items() if isinstance(v, dict) and "value" in v}

    # Save to file
    with open("best_config.json", "w") as f:
        json.dump(best_cfg, f, indent=2)

    print("Extracted best config:", best_cfg)

    # Retrain best config from scratch using same train/val split, then evaluate on test set
    print("Retraining best config from scratch...")
    best_cfg.setdefault("crop_padding", 8)
    best_cfg.setdefault("use_autoaugment", False)
    best_cfg.setdefault("n_holes", 0)
    best_cfg.setdefault("cutout_length", 0)
    best_cfg.setdefault("normalize_mean", CIFAR_MEAN)
    best_cfg.setdefault("normalize_std", CIFAR_STD)
    best_cfg.setdefault("batch_size", 128)
    best_cfg.setdefault("learning_rate", 1e-3)
    best_cfg.setdefault("epochs", 25)
    best_cfg.setdefault("activation", "relu")
    best_cfg.setdefault("optimizer", "sgd")

    # prepare loaders
    train_loader, val_loader, test_loader = get_loaders(best_cfg)

    # build model and optimizer with best config
    model = VGG(make_layers(cfg_vgg6, activation=best_cfg["activation"], batch_norm=True)).to(device)
    opt_args = {"lr": best_cfg["learning_rate"], "weight_decay": 5e-4}
    if best_cfg["optimizer"] == "adam":
        optimizer = torch.optim.Adam(model.parameters(), **opt_args)
    elif best_cfg["optimizer"] == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), momentum=0.9, **opt_args)
    elif best_cfg["optimizer"] == "rmsprop":
        optimizer = torch.optim.RMSprop(model.parameters(), **opt_args)
    elif best_cfg["optimizer"] == "nesterov":
        optimizer = torch.optim.SGD(model.parameters(), momentum=0.9, nesterov=True, **opt_args)
    elif best_cfg["optimizer"] == "adagrad":
        optimizer = torch.optim.Adagrad(model.parameters(), **opt_args)
    elif best_cfg["optimizer"] == "nadam":
        optimizer = torch.optim.NAdam(model.parameters(), **opt_args)
    else:
        raise ValueError(f"Unsupported optimizer: {best_cfg['optimizer']}")

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    # retrain and log final run
    run = wandb.init(project="cifar10-vgg6-assignment", name="final_retrain", config=best_cfg)
    for epoch in range(best_cfg["epochs"]):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        scheduler.step()
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "lr": scheduler.get_last_lr()[0]
        })
        print(f"[retrain] Epoch {epoch+1}/{best_cfg['epochs']}: train_acc={train_acc:.4f}, val_acc={val_acc:.4f}")

    # final test evaluation
    test_loss, test_acc = evaluate(model, test_loader, criterion)
    print(f"Final test accuracy (top-1): {test_acc:.4f}, test_loss: {test_loss:.4f}")

    # save model and log final metrics
    torch.save(model.state_dict(), "vgg6_best_trained.pth")
    wandb.log({"final_test_accuracy": test_acc, "final_test_loss": test_loss})
    run.finish()

    print("Saved best_config.json and vgg6_best_trained.pth")
    print("W&B project: cifar10-vgg6-assignment")
