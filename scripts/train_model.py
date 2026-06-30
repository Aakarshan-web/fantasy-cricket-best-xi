"""Train the model.  Run: python -m scripts.train_model"""
from src.models.train import train

if __name__ == "__main__":
    _pipe, metrics = train()
    print("Test-set metrics:")
    for k, v in metrics.items():
        print(f"  {k:<28}: {v}")
