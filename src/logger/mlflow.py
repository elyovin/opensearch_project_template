from datetime import datetime

import pandas as pd


class MLflowWriter:
    """
    Class for experiment tracking via MLflow.

    See https://mlflow.org/docs/latest/index.html.
    """

    def __init__(
        self,
        logger,
        project_config: dict,
        experiment_name: str = "opensearch_retrieval",
        tracking_uri: str = "mlruns",
        run_name: str = None,
        **kwargs,
    ) -> None:
        """
        Args:
            logger (Logger): logger that logs output.
            project_config (dict): config for the current experiment.
            experiment_name (str): MLflow experiment name.
            tracking_uri (str): MLflow tracking URI.
            run_name (str | None): the name of the run.
        """
        try:
            import mlflow

            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(experiment_name)
            self.run = mlflow.start_run(run_name=run_name)
            mlflow.log_params(
                self._flatten_dict(project_config, max_params=100)
            )
            self.mlflow = mlflow

        except ImportError:
            logger.warning(
                "For use mlflow install it via \n\t pip install mlflow"
            )
            self.mlflow = None

        self.step = 0
        self.mode = ""
        self.timer = datetime.now()

    @staticmethod
    def _flatten_dict(d, parent_key="", sep=".", max_params=100):
        """Flatten nested dict for MLflow params (which don't support nesting)."""
        items = []
        for k, v in d.items():
            key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(
                    MLflowWriter._flatten_dict(v, key, sep).items()
                )
            else:
                items.append((key, v))
            if len(items) >= max_params:
                break
        return dict(items[:max_params])

    def set_step(self, step, mode="eval"):
        self.mode = mode
        self.step = step
        self.timer = datetime.now()

    def _object_name(self, object_name: str) -> str:
        if self.mode:
            return f"{object_name}_{self.mode}"
        return object_name

    def add_scalar(self, scalar_name: str, scalar: float) -> None:
        if self.mlflow is None:
            return
        self.mlflow.log_metric(
            self._object_name(scalar_name), scalar, step=self.step
        )

    def add_scalars(self, scalars: dict) -> None:
        if self.mlflow is None:
            return
        self.mlflow.log_metrics(
            {
                self._object_name(name): value
                for name, value in scalars.items()
            },
            step=self.step,
        )

    def add_text(self, text_name: str, text: str) -> None:
        if self.mlflow is None:
            return
        self.mlflow.log_text(text, f"{self._object_name(text_name)}.html")

    def add_table(self, table_name: str, table: pd.DataFrame) -> None:
        if self.mlflow is None:
            return
        self.mlflow.log_table(
            table, artifact_file=f"{self._object_name(table_name)}.json"
        )
