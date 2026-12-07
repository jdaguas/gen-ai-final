import pandas as pd


def profile_dataset(df: pd.DataFrame) -> dict:
    profile = {
        "row_count": len(df),
        "column_count": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": {}
    }

    for column in df.columns:
        series = df[column]

        info = {
            "dtype": str(series.dtype),
            "missing_count": int(series.isna().sum()),
            "missing_percentage": round(
                float(series.isna().mean() * 100), 2
            ),
            "unique_count": int(series.nunique()),
        }

        if pd.api.types.is_numeric_dtype(series):
            info["type"] = "numeric"

            valid = series.dropna()

            if not valid.empty:
                info["statistics"] = {
                    "mean": float(valid.mean()),
                    "median": float(valid.median()),
                    "min": float(valid.min()),
                    "max": float(valid.max()),
                    "std": (
                        float(valid.std())
                        if len(valid) > 1 else None
                    )
                }

        elif pd.api.types.is_datetime64_any_dtype(series):
            info["type"] = "datetime"

            valid = series.dropna()

            if not valid.empty:
                info["date_range"] = {
                    "start": str(valid.min()),
                    "end": str(valid.max())
                }

        else:
            info["type"] = "categorical"

            info["top_values"] = {
                str(key): int(value)
                for key, value in
                series.value_counts().head(5).items()
            }

        profile["columns"][column] = info

    return profile