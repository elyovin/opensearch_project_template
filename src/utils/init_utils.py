import logging
import os
import random
import secrets
import shutil
import string
import subprocess

import numpy as np
from omegaconf import OmegaConf

from src.logger.logger import setup_logging
from src.utils.io_utils import ROOT_PATH


def set_random_seed(seed: int) -> None:
    """
    Set random seed for reproducibility.

    Args:
        seed (int): defines which seed to use.
    """
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# https://github.com/wandb/wandb/blob/main/wandb/sdk/lib/runid.py
def generate_id(length: int = 8) -> str:
    """
    Generate a random base-36 string of `length` digits.

    Args:
        length (int): length of a string.
    Returns:
        run_id (str): base-36 string with an experiment id.
    """
    alphabet = string.ascii_lowercase + string.digits
    gen = (secrets.choice(alphabet) for _ in range(length))

    return "".join(gen)



def log_git_commit_and_patch(save_dir) -> None:
    """
    Log current git commit and patch to save dir.

    Args:
        save_dir (Path): directory to save patch and commit in
    """
    print("Logging git commit and patch...")
    commit_path = save_dir / "git_commit.txt"
    with commit_path.open("w") as f:
        subprocess.call(["git", "rev-parse", "HEAD"], stdout=f)

    patch_path = save_dir / "git_diff.patch"
    with patch_path.open("w") as f:
        subprocess.call(["git", "diff", "HEAD"], stdout=f)


def saving_init(save_dir, config) -> None:
    """
    Initialize saving by getting run_id.

    Args:
        save_dir (Path): path to the directory to log everything.
        config (DictConfig): hydra config for the current experiment.
    """
    run_id = None

    if save_dir.exists():
        if config.pipeline.override:
            print(f"Overriding save directory '{save_dir}'...")
            shutil.rmtree(str(save_dir))
        else:
            raise ValueError(
                "Save directory exists. Change the name or set override=True"
            )

    save_dir.mkdir(exist_ok=True, parents=True)

    if run_id is None:
        run_id = generate_id(length=config.writer.id_length)

    OmegaConf.set_struct(config, False)
    config.writer.run_id = run_id
    OmegaConf.set_struct(config, True)

    OmegaConf.save(config, save_dir / "config.yaml")

    log_git_commit_and_patch(save_dir)


def setup_saving_and_logging(config):
    """
    Initialize the logger, writer, and saving directory.

    Args:
        config (DictConfig): hydra config for the current experiment.
    Returns:
        logger (Logger): logger that logs output.
    """
    save_dir = ROOT_PATH / config.pipeline.save_dir / config.writer.run_name
    saving_init(save_dir, config)

    setup_logging(save_dir, append=False)

    logger = logging.getLogger("pipeline")
    logger.setLevel(logging.DEBUG)

    return logger

