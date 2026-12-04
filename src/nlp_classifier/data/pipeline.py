import pandas as pd

from .ingestion import download_dataset, load_data, load_additional_data, match_columns
from .splitting import split_dataframe
from .loader import make_loader


def prepare_data(config):
    input_columns = config.data.columns.input_column
    label_columns = config.data.columns.label_column
    group = config.data.columns.group

    main_df = load_data(download_dataset(config.data.main, use_file=True))

    input_column, label_column = match_columns(
        main_df, input_columns, label_columns
    )

    if input_column is None or label_column is None:
        raise ValueError("Main dataset is missing required input or label columns.")

    main_df = (
        main_df
        .rename(columns={input_column: "text", label_column: "label"})
        .dropna(subset=["text", "label"])
    )

    train_df, val_df = split_dataframe(
        df=main_df,
        strategy=config.data.split.strategy,
        test_size=config.data.split.validation_size,
        random_state=config.experiment.seed,
        group=group,
    )

    columns = ["text", "label"]
    train_df, val_df = (
        df.loc[:, columns].reset_index(drop=True)
        for df in (train_df, val_df)
    )

    if config.data.external.enabled:
        external_df = load_additional_data(
            config.data.external.sources,
            config.data.supported_formats,
            input_columns,
            label_columns,
        )

        external_df = external_df.loc[:, columns].reset_index(drop=True)

        num_samples = config.data.external.num_samples
        if num_samples is not None:
            external_df = external_df.sample(
                n=num_samples,
                random_state=config.experiment.seed,
            )

        if config.data.external.include_in_training:
            train_df = pd.concat(
                [train_df, external_df],
                ignore_index=True,
            )

    return make_loader(
        train_df=train_df,
        val_df=val_df,
        config=config,
    )