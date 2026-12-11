"""Weights & Biases helpers. The API key stays in the environment."""

import os


def report_to() -> str:
    if os.environ.get("WANDB_MODE") == "disabled":
        return "none"
    return "wandb"


def start_run(cfg: dict):
    import wandb

    if os.environ.get("WANDB_MODE") == "disabled":
        return None
    block = cfg.get("wandb") or {}
    logged = {key: value for key, value in cfg.items() if key != "wandb"}
    return wandb.init(
        project=block.get("project", "hr-llm-alignment"),
        name=block.get("run_name"),
        tags=block.get("tags"),
        config=logged,
        mode=os.environ.get("WANDB_MODE", "online"),
    )


def finish_run() -> None:
    import wandb

    if wandb.run is not None:
        wandb.finish()
