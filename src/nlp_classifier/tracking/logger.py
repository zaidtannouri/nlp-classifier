from pathlib import Path
import csv

from omegaconf import OmegaConf


class CSVLogger:
    def __init__(self, fieldnames, config):
        self.save_path = Path(config.logging.save_path)
        self.save_path.mkdir(parents=True, exist_ok=True)

        run_name = config.run.name

        self.runs_path = self.save_path / f"{run_name}_runs.csv"
        self.metrics_path = self.save_path / f"{run_name}_metrics.csv"

        self.fieldnames = [*fieldnames, "run_id"]
        cfg = self.flatten_config(config)

        if self.runs_path.exists():
            with self.runs_path.open("r", newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)

                if reader.fieldnames != list(cfg.keys()) + ["run_id"]:
                    raise ValueError(
                        "Run CSV schema mismatch. "
                        "The configuration fields differ from the existing CSV."
                    )

                run_ids = [
                    int(row["run_id"])
                    for row in reader
                    if row["run_id"]
                ]

            self.run_id = max(run_ids, default=0) + 1
        else:
            self.run_id = 1

        cfg["run_id"] = self.run_id

        with self.runs_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=cfg.keys())

            if file.tell() == 0:
                writer.writeheader()

            writer.writerow(cfg)

        if not self.metrics_path.exists():
            with self.metrics_path.open("w", newline="", encoding="utf-8") as file:
                csv.DictWriter(
                    file, fieldnames=self.fieldnames
                ).writeheader()

    def log_metrics(self, metrics):
        with self.metrics_path.open("a", newline="", encoding="utf-8") as file:
            csv.DictWriter(
                file, fieldnames=self.fieldnames
            ).writerow({**metrics, "run_id": self.run_id})

    @staticmethod
    def flatten_config(config):
        config = OmegaConf.to_container(config, resolve=True)

        def flatten(key, value):
            if not isinstance(value, dict):
                return {key: value}

            result = {}
            for k, v in value.items():
                child_key = f"{key}.{k}" if key else k
                result.update(flatten(child_key, v))

            return result

        return flatten("", config)
