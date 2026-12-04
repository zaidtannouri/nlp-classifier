
from pathlib import Path
import csv

from omegaconf import OmegaConf


class CSVLogger:
    def __init__(self, fieldnames, config):
        self.save_path = Path(config.artifacts.directory) / "logs" / config.experiment.name
        self.save_path.mkdir(parents=True, exist_ok=True)

        run_name = config.experiment.name

        self.runs_path = self.save_path / f"{run_name}_runs.csv"
        self.metrics_path = self.save_path / f"{run_name}_metrics.csv"

        self.fieldnames = [*fieldnames, "run_id"]

        cfg = self.flatten_config(config)
        cfg_fields = [*cfg.keys(), "run_id"]

        self.validate_schema(self.runs_path, cfg_fields)
        self.validate_schema(self.metrics_path, self.fieldnames)

        run_ids = self.load_run_ids()

        self.run_id = max(run_ids, default=0) + 1
        cfg["run_id"] = self.run_id

        self.append_row(self.runs_path, cfg, cfg_fields)
        self.create_file(self.metrics_path, self.fieldnames)

    @staticmethod
    def validate_schema(path, expected_fields):
        if not path.exists() or path.stat().st_size == 0:
            return

        with path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.reader(file)
            existing_fields = next(reader, None)

        if existing_fields != expected_fields:
            existing = set(existing_fields or [])
            expected = set(expected_fields)

            missing = expected - existing
            unexpected = existing - expected

            raise ValueError(
                f"CSV schema mismatch: {path.name}\n"
                f"Missing columns: {sorted(missing)}\n"
                f"Unexpected columns: {sorted(unexpected)}\n"
                f"Existing order: {existing_fields}\n"
                f"Expected order: {expected_fields}"
            )

    def load_run_ids(self):
        if not self.runs_path.exists() or self.runs_path.stat().st_size == 0:
            return []

        with self.runs_path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)

            return [
                int(row["run_id"])
                for row in reader
                if row.get("run_id")
            ]

    @staticmethod
    def append_row(path, row, fieldnames):
        file_exists = path.exists() and path.stat().st_size > 0

        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)

            if not file_exists:
                writer.writeheader()

            writer.writerow(row)

    @staticmethod
    def create_file(path, fieldnames):
        if path.exists() and path.stat().st_size > 0:
            return

        with path.open("w", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, fieldnames=fieldnames).writeheader()

    def log_metrics(self, metrics):
        self.append_row(
            self.metrics_path,
            {**metrics, "run_id": self.run_id},
            self.fieldnames,
        )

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
