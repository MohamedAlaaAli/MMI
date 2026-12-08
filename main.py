import argparse

import wandb

from src.trainer import Trainer

wandb.login()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", help="Path to a configs/*.json file")
    args = parser.parse_args()

    trainer = Trainer(config_path=args.config_path)
    trainer.fit()