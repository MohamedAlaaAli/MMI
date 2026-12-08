"""Command-line entry point for training a model from a JSON config."""

import argparse

import wandb

from src.trainer import Trainer


def main():
    """Parse a config path, authenticate with W&B, and train the model."""
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", help="Path to a configs/*.json file")
    args = parser.parse_args()

    wandb.login()
    trainer = Trainer(config_path=args.config_path)
    trainer.fit()


if __name__ == "__main__":
    main()