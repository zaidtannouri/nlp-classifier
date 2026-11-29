from .ingestion import read_dataframe, acquire_kaggle_data, acquire_external_data
from .splitting import split_dataframe
from .loader import make_loader

import pandas as pd


def prepare_data(config):
    # Load dataframe
    if config.data.source == "local":
        main_df = read_dataframe(file_path=config.data.local.train_path)
    elif config.data.source == "kaggle":
        main_df = acquire_kaggle_data(
            dataset=config.data.kaggle.dataset,
            train_file=config.data.kaggle.train_file,
        )
    else:
        raise ValueError("Unknown source type: {}".format(config.data.source))

    main_df.rename(columns={config.data.columns.source_label: config.data.columns.label}, inplace=True)

    train_df, val_df = split_dataframe(
        df=main_df,
        strategy=config.data.split.strategy,
        test_size=config.data.split.validation_size,
        random_state=config.run.seed,
        group=config.data.columns.group,
    )

    columns = [config.data.columns.text, config.data.columns.label]

    train_df, val_df = (df.loc[:, columns].reset_index(drop=True) for df in (train_df, val_df))

    if config.data.external.enabled:
        external_df = acquire_external_data(
            dataset_paths=config.data.external.sources,
            file_format=config.data.external.file_format,
            label_columns=config.data.external.label_columns,
            text=config.data.columns.text,
            label=config.data.columns.label,
            verbose=config.data.external.verbose,
        )

        if config.data.external.num_samples is not None:
            external_df = external_df.sample(config.data.external.num_samples)

        external_df = external_df.loc[:, columns].reset_index(drop=True)

        if config.data.external.include_in_training:
            train_df = pd.concat([train_df, external_df], axis=0, ignore_index=True)


    return make_loader(
        train_df=train_df,
        val_df=val_df,
        config=config,
    )





