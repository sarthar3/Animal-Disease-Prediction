import numpy as np
import pandas as pd


def preprocess_input(input_data, feature_names, encoders):
    """
    Preprocess user input into a single-row DataFrame aligned with the exact
    feature_names the model was trained on (avoiding sklearn feature-name warnings).
    """
    input_df = pd.DataFrame([input_data])
    categorical_cols = ['animal_type', 'breed', 'gender']

    for col in categorical_cols:
        if col in input_df.columns and col in encoders:
            encoder = encoders[col]
            encoded = encoder.transform(input_df[[col]])
            encoded_df = pd.DataFrame(
                encoded,
                columns=[f"{col}_{cat}" for cat in encoder.categories_[0]],
                index=input_df.index,
            )
            input_df = pd.concat([input_df.drop(col, axis=1), encoded_df], axis=1)

    full_input = pd.DataFrame(0.0, index=range(1), columns=feature_names)
    for col in input_df.columns:
        if col in full_input.columns:
            full_input[col] = pd.to_numeric(input_df[col], errors='coerce').fillna(0.0).values

    return full_input
