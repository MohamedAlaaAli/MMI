import argparse

import wandb

from trainer import Trainer

wandb.login(key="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")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", help="Path to a configs/*.json file")
    args = parser.parse_args()

    trainer = Trainer(config_path=args.config_path)
    trainer.fit()