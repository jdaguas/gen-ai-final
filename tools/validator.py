import pandas as pd
import numpy as np

from state import AnalysisPlan


def validate_plan(
    plan: AnalysisPlan,
    df: pd.DataFrame
) -> list[str]:

    errors = []

    # Check that referenced columns exist
    for field in ["x_column", "y_column", "group_by"]:

        column = getattr(plan, field)

        if column is not None and column not in df.columns:
            errors.append(
                f"{field} references nonexistent column "
                f"'{column}'. Available columns: "
                f"{list(df.columns)}"
            )

    if errors:
        return errors

    def require_column(column, field):

        if column is None:
            errors.append(f"{field} is required.")
            return False

        return True

    def require_numeric(column, field):

        if not require_column(column, field):
            return

        if not pd.api.types.is_numeric_dtype(df[column]):

            errors.append(
                f"Column '{column}' must be numeric."
            )

    # Allowed chart types for each operation
    allowed_charts = {
        "aggregate": ["none", "bar"],
        "groupby": ["bar", "pie", "none"],
        "correlation": ["scatter", "none"],
        "distribution": ["histogram", "none"],
        "trend": ["line", "none"],
        "comparison": ["box", "none"]
    }

    if plan.chart_type not in allowed_charts[plan.operation]:

        errors.append(
            f"Chart '{plan.chart_type}' is inappropriate "
            f"for operation '{plan.operation}'. "
            f"Use one of "
            f"{allowed_charts[plan.operation]}."
        )

    # Aggregation
    if plan.operation == "aggregate":

        require_column(plan.y_column, "y_column")

        if plan.aggregation != "count":
            require_numeric(plan.y_column, "y_column")

        if plan.aggregation == "none":
            errors.append(
                "Aggregate operation requires an aggregation."
            )

    # Grouped aggregation
    elif plan.operation == "groupby":

        group_column = plan.group_by or plan.x_column

        require_column(group_column, "group_by or x_column")
        require_column(plan.y_column, "y_column")

        if plan.aggregation != "count":
            require_numeric(plan.y_column, "y_column")

        if plan.aggregation == "none":
            errors.append(
                "Groupby operation requires an aggregation."
            )

        if group_column == plan.y_column:
            errors.append(
                "Grouping and target columns must differ."
            )

    # Correlation
    elif plan.operation == "correlation":

        require_numeric(plan.x_column, "x_column")
        require_numeric(plan.y_column, "y_column")

        if plan.x_column == plan.y_column:
            errors.append(
                "Correlation requires two different columns."
            )

    # Distribution
    elif plan.operation == "distribution":

        require_numeric(plan.x_column, "x_column")

    # Temporal trend
    elif plan.operation == "trend":

        require_numeric(plan.y_column, "y_column")

        if require_column(plan.x_column, "x_column"):

            series = df[plan.x_column].dropna()

            if pd.api.types.is_numeric_dtype(series):

                errors.append(
                    "Trend analysis requires a date column, "
                    "not an ordinary numeric column."
                )

            elif series.empty:

                errors.append("Date column is empty.")

            else:

                parsed = pd.to_datetime(
                    series,
                    errors="coerce"
                )

                valid_ratio = parsed.notna().mean()

                if valid_ratio < 0.8:

                    errors.append(
                        f"Column '{plan.x_column}' does not "
                        "contain enough valid dates."
                    )

    # Group comparison
    elif plan.operation == "comparison":

        require_column(plan.x_column, "x_column")
        require_numeric(plan.y_column, "y_column")

        if plan.x_column == plan.y_column:

            errors.append(
                "Comparison requires different columns."
            )

    return list(dict.fromkeys(errors))


def validate_result(
    plan: AnalysisPlan,
    result: dict
) -> list[str]:

    errors = []

    data = result.get("data")

    if data is None or data.empty:

        errors.append(
            "Analysis returned no valid data."
        )

        return errors

    numeric_data = data.select_dtypes(
        include="number"
    )

    if not numeric_data.empty:

        if not np.isfinite(
            numeric_data.to_numpy(dtype=float)
        ).all():

            errors.append(
                "Analysis contains missing or "
                "non-finite numeric values."
            )

    for key, value in result.get("statistics", {}).items():

        if isinstance(value, (float, np.floating)):

            if not np.isfinite(value):

                errors.append(
                    f"Statistic '{key}' is not finite."
                )

    if plan.chart_type == "pie":

        values = data[plan.y_column]

        if (values < 0).any():

            errors.append(
                "Pie charts cannot represent negative values."
            )

        if values.sum() <= 0:

            errors.append(
                "Pie chart requires a positive total."
            )

    if plan.operation == "correlation":

        correlation = result["statistics"].get(
            "pearson_correlation"
        )

        if correlation is None or not -1 <= correlation <= 1:

            errors.append(
                "Invalid Pearson correlation coefficient."
            )

    return errors