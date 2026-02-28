from datetime import datetime

import pandas as pd


class WandBWriter:
    """
    Class for experiment tracking via WandB.

    See https://docs.wandb.ai/.
    """

    def __init__(
        self,
        logger,
        project_config: dict,
        project_name: str,
        entity=None,
        run_id=None,
        run_name=None,
        mode="online",
        **kwargs,
    ) -> None:
        """
        Args:
            logger (Logger): logger that logs output.
            project_config (dict): config for the current experiment.
            project_name (str): name of the project inside experiment tracker.
            entity (str | None): name of the entity inside experiment tracker.
            run_id (str | None): the id of the current run.
            run_name (str | None): the name of the run.
            mode (str): if online, log data to the remote server.
        """
        try:
            import wandb

            wandb.login()

            self.run_id = run_id

            wandb.init(
                project=project_name,
                entity=entity,
                config=project_config,
                name=run_name,
                resume="allow",
                id=self.run_id,
                mode=mode,
                save_code=kwargs.get("save_code", False),
            )
            self.wandb = wandb

        except ImportError:
            logger.warning("For use wandb install it via \n\t pip install wandb")

        self.step = 0
        self.mode = ""
        self.timer = datetime.now()

    def set_step(self, step, mode="eval"):
        """
        Define current step and mode for the tracker.

        Args:
            step (int): current step.
            mode (str): current mode (partition name).
        """
        self.mode = mode
        self.step = step
        self.timer = datetime.now()

    def _object_name(self, object_name: str) -> str:
        if self.mode:
            return f"{object_name}_{self.mode}"

        return object_name

    def add_scalar(self, scalar_name: str, scalar: float) -> None:
        """
        Log a scalar to the experiment tracker.
        """
        self.wandb.log(
            {self._object_name(scalar_name): scalar},
            step=self.step,
        )

    def add_scalars(self, scalars: dict) -> None:
        """
        Log several scalars to the experiment tracker.
        """
        self.wandb.log(
            {
                self._object_name(scalar_name): scalar
                for scalar_name, scalar in scalars.items()
            },
            step=self.step,
        )

    def add_text(self, text_name: str, text: str) -> None:
        """
        Log text to the experiment tracker.
        """
        self.wandb.log(
            {self._object_name(text_name): self.wandb.Html(text)}, step=self.step
        )

    def add_table(self, table_name: str, table: pd.DataFrame) -> None:
        """
        Log table to the experiment tracker.
        """
        self.wandb.log(
            {self._object_name(table_name): self.wandb.Table(dataframe=table)},
            step=self.step,
        )
