Commands:

pip install -r requirements.txt (include torch, torchvision, wandb etc.,)

Make sure wandb login is done before running the script to log data.

python train.py to run sweep and retrain best config (ensure W&B API key set)

python test.py --config best_config.json --weights vgg6_best_trained.pth

Environment: Python 3.8+, PyTorch matching your CUDA, W&B CLI configured.

Seeds: SEED=42 used for reproducible split and initialization.