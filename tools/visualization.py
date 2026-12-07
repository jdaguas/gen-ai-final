import plotly.express as px

from state import AnalysisPlan


def generate_visualization(
    plan: AnalysisPlan,
    result: dict
):

    data = result["data"]
    chart_type = plan.chart_type

    if chart_type == "none":
        return None

    if data is None or data.empty:
        raise ValueError(
            "No data available for visualization."
        )

    x_column = plan.x_column
    y_column = plan.y_column

    if plan.operation == "groupby":
        x_column = plan.group_by or plan.x_column

    if plan.operation == "aggregate":
        x_column = "metric"
        y_column = "value"

    if chart_type == "bar":

        fig = px.bar(
            data,
            x=x_column,
            y=y_column,
            title=plan.title
        )

    elif chart_type == "line":

        fig = px.line(
            data,
            x=x_column,
            y=y_column,
            markers=True,
            title=plan.title
        )

    elif chart_type == "scatter":

        fig = px.scatter(
            data,
            x=x_column,
            y=y_column,
            title=plan.title
        )

    elif chart_type == "histogram":

        fig = px.histogram(
            data,
            x=x_column,
            title=plan.title
        )

    elif chart_type == "box":

        fig = px.box(
            data,
            x=x_column,
            y=y_column,
            points="outliers",
            title=plan.title
        )

    elif chart_type == "pie":

        fig = px.pie(
            data,
            names=x_column,
            values=y_column,
            title=plan.title
        )

    else:
        raise ValueError(
            f"Unsupported chart type: {chart_type}"
        )

    fig.update_layout(
        template="plotly_white",
        height=500,
        margin=dict(l=40, r=40, t=60, b=40)
    )

    return fig