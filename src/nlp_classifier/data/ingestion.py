from pathlib import Path

import kagglehub
import pandas as pd

import os


def read_dataframe(file_path):
    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(file_path)

    elif suffix == ".parquet":
        return pd.read_parquet(file_path)

    raise ValueError(f"Unsupported file format: {suffix}")


def acquire_external_data(
    dataset_paths,
    file_format,
    label_columns,
    text="text",
    label="label",
    verbose=True,
):
    external_dfs = []

    for dataset_path in dataset_paths:
        try:
            data_dir = Path(kagglehub.dataset_download(dataset_path))
        except Exception as e:
            if verbose:
                print(f"Download failed: {dataset_path} | {e}")
            continue

        data_files = (
            file for file in data_dir.rglob("*")
            if file.is_file() and file.suffix.lower() in file_format
        )

        for data_file in data_files:
            try:
                df = read_dataframe(data_file)
            except Exception as e:
                if verbose:
                    print(f"Could not read {data_file.name}: {e}")
                continue

            source_label = next(
                (col for col in label_columns if col in df.columns),
                None,
            )

            if text not in df.columns or source_label is None:
                if verbose:
                    print(f"Skipping {data_file.name}: missing required columns.")
                continue

            df = df.rename(columns={source_label: label})
            df = df[[text, label]].copy()

            df["data_source"] = dataset_path

            df = df.dropna(subset=[text, label])
            df[text] = df[text].astype(str).str.strip()
            df[label] = df[label].astype(str).str.strip()

            df = df[
                (df[text] != "") &
                (df[label] != "")
            ]

            if df.empty:
                continue

            external_dfs.append(df)

            if verbose:
                print(
                    f"Loaded {len(df):,} rows: "
                    f"{dataset_path} / {data_file.name}"
                )

    if not external_dfs:
        raise ValueError("No usable external datasets were found.")

    external_df = pd.concat(external_dfs, ignore_index=True)

    before = len(external_df)
    external_df = external_df.drop_duplicates(
        subset=text
    ).reset_index(drop=True)

    if verbose:
        print("\nEXTERNAL DATA SUMMARY")
        print("-" * 50)
        print(f"Rows: {len(external_df):,}")
        print(f"Duplicates removed: {before - len(external_df):,}")

        print("\nLabel distribution:")
        print(external_df[label].value_counts())

        print("\nRows per source:")
        print(external_df["data_source"].value_counts())

    return external_df


def acquire_kaggle_data(dataset, train_file):
    try:
        data_dir = Path(kagglehub.dataset_download(dataset))
    except ValueError:
        kaggle_token = os.getenv("KAGGLE_API_TOKEN")
        if not kaggle_token:
            raise ValueError(f"Kaggle API token not provided: {dataset}")

        data_dir = Path(kagglehub.competition_download(dataset))


    return read_dataframe(data_dir / train_file)