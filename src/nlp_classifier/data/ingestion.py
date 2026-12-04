from pathlib import Path

import kagglehub
import pandas as pd
from huggingface_hub import snapshot_download


READERS = {
    ".csv": pd.read_csv,
    ".parquet": pd.read_parquet,
}


def download_dataset(source, use_file=False):
    if source.provider == "local":
        dataset_path = Path(source.path)

    elif source.provider == "kaggle":
        downloaders = {
            "dataset": kagglehub.dataset_download,
            "competition": kagglehub.competition_download,
        }

        downloader = downloaders.get(source.resource)
        if downloader is None:
            raise ValueError(f"Unsupported Kaggle resource: {source.resource}")

        dataset_path = Path(downloader(source.id))

    elif source.provider == "huggingface":
        dataset_path = Path(snapshot_download(source.id, repo_type="dataset"))

    else:
        raise ValueError(f"Unsupported provider: {source.provider}")

    return dataset_path / source.file if use_file else dataset_path


def find_data_files(dataset_path, formats):
    formats = {f".{fmt.lower().lstrip('.')}" for fmt in formats}

    return [
        path for path in Path(dataset_path).rglob("*")
        if path.is_file() and path.suffix.lower() in formats
    ]


def load_data(file_path):
    reader = READERS.get(file_path.suffix.lower())

    if reader is None:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")

    return reader(file_path)


def match_columns(data_frame, input_columns, label_columns):
    columns = set(data_frame.columns)

    return (
        next((col for col in input_columns if col in columns), None),
        next((col for col in label_columns if col in columns), None),
    )


def load_additional_data(sources, formats, input_columns, label_columns):
    dataframes = []

    for source in sources:
        dataset_path = download_dataset(source)

        for file_path in find_data_files(dataset_path, formats):
            data_frame = load_data(file_path)
            input_column, label_column = match_columns(
                data_frame, input_columns, label_columns
            )

            if input_column is None or label_column is None:
                continue

            dataframes.append(
                data_frame[[input_column, label_column]]
                .rename(columns={input_column: "text", label_column: "label"})
                .dropna(subset=["text", "label"])
            )

    if not dataframes:
        return pd.DataFrame(columns=["text", "label"])

    return (
        pd.concat(dataframes, ignore_index=True)
        .drop_duplicates(subset=["text"])
        .reset_index(drop=True)
    )