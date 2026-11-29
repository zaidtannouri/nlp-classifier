from sklearn.model_selection import train_test_split, GroupShuffleSplit


def split_dataframe(df, strategy, test_size=0.2, random_state=42, group=None):
    if strategy == 'random':
        return train_test_split(df, test_size=test_size, random_state=random_state, shuffle=True)
    elif strategy == "stratified_group":
        groups = df[group] if group is not None else None

        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)

        train_idx, test_idx = next(splitter.split(df, groups=groups))

        train_df = df.iloc[train_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)

        return train_df, test_df

    else:
        raise ValueError(f"Unknown strategy {strategy}")
