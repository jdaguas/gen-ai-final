from typing import Literal, Optional
from pydantic import BaseModel, Field
from typing import TypedDict, Any
import pandas as pd

class AnalysisPlan(BaseModel):

    title: str
    explanation: str

    operation: Literal[
        "aggregate",
        "groupby",
        "correlation",
        "distribution",
        "trend",
        "comparison"
    ]

    x_column: Optional[str] = None
    y_column: Optional[str] = None
    group_by: Optional[str] = None

    aggregation: Literal[
        "sum",
        "mean",
        "median",
        "count",
        "min",
        "max",
        "none"
    ] = "none"

    chart_type: Literal[
        "bar",
        "line",
        "scatter",
        "histogram",
        "box",
        "pie",
        "none"
    ]

    sort_order: Literal[
        "ascending",
        "descending",
        "none"
    ] = "none"

    limit: Optional[int] = Field(
        default=None,
        ge=1
    )

class AnalysisState(TypedDict, total=False):

    question: str
    dataframe: pd.DataFrame
    profile: dict

    plan: Optional[AnalysisPlan]
    result: Optional[dict]
    figure: Any

    errors: list[str]
    error_history: list[str]
    feedback: str

    attempts: int
    max_attempts: int

    status: str
    trace: list[str]

    interpretation: str