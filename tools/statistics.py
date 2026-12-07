import pandas as pd

from scipy.stats import pearsonr
from state import AnalysisPlan


def execute_analysis(
    df: pd.DataFrame,
    plan: AnalysisPlan
) -> dict:

    operation = plan.operation

    result = {
        "operation": operation,
        "data": None,
        "statistics": {}
    }

    # Single numerical aggregation
    if operation == "aggregate":

        series = df[plan.y_column].dropna()

        value = series.agg(plan.aggregation)

        result["data"] = pd.DataFrame({
            "metric": [plan.aggregation],
            "value": [value]
        })

        result["statistics"] = {
            "value": float(value),
            "aggregation": plan.aggregation
        }

    # Grouped aggregation
    elif operation == "groupby":

        group_column = plan.group_by or plan.x_column

        grouped = (
            df.groupby(group_column)[plan.y_column]
            .agg(plan.aggregation)
            .reset_index()
        )

        if plan.sort_order != "none":

            grouped = grouped.sort_values(
                by=plan.y_column,
                ascending=(
                    plan.sort_order == "ascending"
                )
            )

        if plan.limit is not None:
            grouped = grouped.head(plan.limit)

        result["data"] = grouped

        result["statistics"] = {
            "number_of_groups": len(grouped),
            "maximum": float(
                grouped[plan.y_column].max()
            ),
            "minimum": float(
                grouped[plan.y_column].min()
            )
        }

    # Correlation between numerical variables
    elif operation == "correlation":

        clean = df[
            [plan.x_column, plan.y_column]
        ].dropna()

        if len(clean) < 3:
            raise ValueError(
                "Correlation requires at least "
                "three valid observations."
            )

        if (
            clean[plan.x_column].nunique() < 2
            or clean[plan.y_column].nunique() < 2
        ):
            raise ValueError(
                "Correlation requires nonconstant variables."
            )

        correlation, p_value = pearsonr(
            clean[plan.x_column],
            clean[plan.y_column]
        )

        result["data"] = clean

        result["statistics"] = {
            "pearson_correlation": float(correlation),
            "p_value": float(p_value),
            "sample_size": len(clean)
        }

    # Numerical distribution
    elif operation == "distribution":

        series = df[plan.x_column].dropna()

        result["data"] = series.to_frame()

        result["statistics"] = {
            "mean": float(series.mean()),
            "median": float(series.median()),
            "standard_deviation": (
                float(series.std())
                if len(series) > 1 else None
            ),
            "minimum": float(series.min()),
            "maximum": float(series.max()),
            "sample_size": len(series)
        }

    # Temporal trends
    elif operation == "trend":

        temp = df[
            [plan.x_column, plan.y_column]
        ].copy()

        temp[plan.x_column] = pd.to_datetime(
            temp[plan.x_column],
            errors="coerce"
        )

        temp = temp.dropna()

        aggregation = (
            plan.aggregation
            if plan.aggregation != "none"
            else "sum"
        )

        trend = (
            temp.groupby(plan.x_column)[plan.y_column]
            .agg(aggregation)
            .reset_index()
            .sort_values(plan.x_column)
        )

        if trend.empty:
            raise ValueError(
                "No valid observations for trend analysis."
            )

        result["data"] = trend

        first_value = float(
            trend[plan.y_column].iloc[0]
        )

        last_value = float(
            trend[plan.y_column].iloc[-1]
        )

        result["statistics"] = {
            "first_value": first_value,
            "last_value": last_value,
            "absolute_change": last_value - first_value,
            "percentage_change": (
                (last_value - first_value)
                / first_value * 100
                if first_value != 0 else None
            )
        }

    # Compare distributions across categories
    elif operation == "comparison":

        clean = df[
            [plan.x_column, plan.y_column]
        ].dropna()

        summary = (
            clean.groupby(plan.x_column)[plan.y_column]
            .agg(["mean", "median", "min", "max", "count"])
            .reset_index()
        )

        result["data"] = clean

        result["statistics"] = {
            "group_summary": summary.to_dict(
                orient="records"
            )
        }

    else:
        raise ValueError(
            f"Unsupported operation: {operation}"
        )

    return result