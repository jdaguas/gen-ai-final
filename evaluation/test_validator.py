import pandas as pd

from state import AnalysisPlan
from tools.validator import validate_plan


df = pd.DataFrame({
    "category": ["A", "B", "A"],
    "revenue": [100, 200, 300]
})


def test_nonexistent_column():

    plan = AnalysisPlan(
        title="Invalid analysis",
        explanation="Testing validation",
        operation="aggregate",
        y_column="profit",
        aggregation="mean",
        chart_type="none"
    )

    errors = validate_plan(plan, df)

    assert len(errors) > 0


def test_invalid_numeric_column():

    plan = AnalysisPlan(
        title="Invalid aggregation",
        explanation="Testing validation",
        operation="aggregate",
        y_column="category",
        aggregation="mean",
        chart_type="none"
    )

    errors = validate_plan(plan, df)

    assert len(errors) > 0


def test_invalid_chart():

    plan = AnalysisPlan(
        title="Invalid chart",
        explanation="Testing validation",
        operation="distribution",
        x_column="revenue",
        chart_type="pie"
    )

    errors = validate_plan(plan, df)

    assert len(errors) > 0


def test_valid_plan():

    plan = AnalysisPlan(
        title="Revenue by category",
        explanation="Testing validation",
        operation="groupby",
        group_by="category",
        y_column="revenue",
        aggregation="sum",
        chart_type="bar"
    )

    errors = validate_plan(plan, df)

    assert len(errors) == 0