# test.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import argparse
import os
from model import VGG, make_layers, cfg_vgg6
from data_loader import get_loaders

# Reproducibility
SEED = 42
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            loss = criterion(out, labels)
            total_loss += loss.item()
            _, pred = out.max(1)
            correct += pred.eq(labels).sum().item()
            total += labels.size(0)
    return total_loss / len(loader), correct / total

def main(config_path, weights_path):
    # Load config
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path) as f:
        cfg = json.load(f)

    # Load model weights
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Model weights file not found: {weights_path}")

    # Get test loader
    _, _, test_loader = get_loaders(cfg)

    # Build model
    model = VGG(make_layers(cfg_vgg6, activation=cfg["activation"])).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))

    # Evaluate
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc = evaluate(model, test_loader, criterion)

    print(f"\nFinal Test Accuracy: {test_acc * 100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, help="Path to best config JSON")
    parser.add_argument("--weights", type=str, help="Path to saved model weights")
    args = parser.parse_args()

    # Use provided paths or default to current directory
    config_path = args.config if args.config else "best_config.json"
    weights_path = args.weights if args.weights else "vgg6_best_trained.pth"

    main(config_path, weights_path)
