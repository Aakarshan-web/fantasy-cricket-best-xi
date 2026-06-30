"""Thin CLI entry point: python -m scripts.run_etl"""
from src.etl.build_dataset import build_dataset

if __name__ == "__main__":
    build_dataset()
