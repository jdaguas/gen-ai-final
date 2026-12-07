import os
import json

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from state import AnalysisPlan


load_dotenv()


SYSTEM_PROMPT = """
You are an expert data analyst and visualization planner.

Your responsibility is to convert a user's natural
language question into a structured analysis plan.

You will receive a dataset profile containing column
names, data types, missing values, and statistics.

Rules:

1. Only reference columns that exist in the dataset.
2. Do not invent data or numerical results.
3. Select an operation appropriate for the question.
4. Select a visualization appropriate for the data.
5. Use numeric columns for numerical calculations.
6. Use scatter plots for relationships between
   numeric variables.
7. Use line charts for temporal trends.
8. Use bar charts for categorical comparisons.
9. Use histograms for numerical distributions.
10. Do not imply causation from correlation.
11. Explain why the selected analysis is appropriate.
12. The execution engine will perform all calculations.

For groupby operations:
- group_by specifies the grouping column.
- y_column specifies the numerical target.
- aggregation specifies how values are combined.

For correlations:
- x_column and y_column must be numeric.

For trends:
- x_column represents time.
- y_column represents the measured variable.

For distributions:
- x_column represents the variable being analyzed.

For comparisons:
- x_column represents the grouping variable.
- y_column represents the measured variable.
"""


def generate_plan(
    question: str,
    profile: dict,
    feedback: str = ""
) -> AnalysisPlan:

    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0
    )

    structured_llm = llm.with_structured_output(
        AnalysisPlan,
        method="json_schema"
    )

    user_prompt = f"""
    Dataset profile:
    {json.dumps(profile, indent=2)}

    User question:
    {question}

    Previous validation feedback:
    {feedback or "None"}

    Generate an appropriate analysis plan.
    """

    plan = structured_llm.invoke([
        ("system", SYSTEM_PROMPT),
        ("human", user_prompt)
    ])

    return plan