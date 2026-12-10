import json
import time
import math
from pathlib import Path

import pandas as pd

from agents.planner import generate_plan
from tools.profiler import profile_dataset
from tools.statistics import execute_analysis
from tools.visualization import generate_visualization
from tools.validator import validate_plan, validate_result


ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "evaluation"


CONFIGURATIONS = {
    "baseline": {
        "use_rag": False,
        "use_validation": False,
        "max_attempts": 1
    },
    "validation_only": {
        "use_rag": False,
        "use_validation": True,
        "max_attempts": 3
    },
    "full_visgen": {
        "use_rag": True,
        "use_validation": True,
        "max_attempts": 3
    }
}


def compare_plan(plan, expected):

    operation_correct = (
        plan.operation == expected["operation"]
    )

    chart_correct = (
        plan.chart_type == expected["chart_type"]
    )

    columns_correct = True

    # Pearson correlation is symmetric.
    if expected["operation"] == "correlation":

        columns_correct = (
            {plan.x_column, plan.y_column}
            ==
            {
                expected["x_column"],
                expected["y_column"]
            }
        )

    else:

        for field in ["x_column", "y_column"]:

            if field in expected:

                if getattr(plan, field) != expected[field]:
                    columns_correct = False

        if "group_by" in expected:

            actual_group = plan.group_by or plan.x_column

            if actual_group != expected["group_by"]:
                columns_correct = False

    aggregation_correct = True

    if "aggregation" in expected:

        actual = plan.aggregation

        if plan.operation == "trend" and actual == "none":
            actual = "sum"

        aggregation_correct = (
            actual == expected["aggregation"]
        )

    sort_correct = (
        plan.sort_order == expected.get(
            "sort_order", "none"
        )
        if "sort_order" in expected else True
    )

    return {
        "operation_correct": operation_correct,
        "chart_correct": chart_correct,
        "columns_correct": columns_correct,
        "aggregation_correct": aggregation_correct,
        "sort_correct": sort_correct,
        "plan_correct": all([
            operation_correct,
            chart_correct,
            columns_correct,
            aggregation_correct,
            sort_correct
        ])
    }


def close_enough(actual, expected):

    try:

        return math.isclose(
            float(actual),
            float(expected),
            rel_tol=1e-6,
            abs_tol=1e-8
        )

    except (TypeError, ValueError):
        return False


def check_numerical_result(df, expected, result):

    if result is None:
        return False

    operation = expected["operation"]

    if result["operation"] != operation:
        return False

    stats = result["statistics"]

    x = expected.get("x_column")
    y = expected.get("y_column")
    group = expected.get("group_by")
    agg = expected.get("aggregation")

    try:

        if operation == "aggregate":

            expected_value = df[y].dropna().agg(agg)

            return close_enough(
                stats["value"],
                expected_value
            )

        elif operation == "correlation":

            clean = df[[x, y]].dropna()

            expected_value = clean[x].corr(clean[y])

            return (
                close_enough(
                    stats["pearson_correlation"],
                    expected_value
                )
                and stats["sample_size"] == len(clean)
            )

        elif operation == "distribution":

            series = df[x].dropna()

            expected_stats = {
                "mean": series.mean(),
                "median": series.median(),
                "minimum": series.min(),
                "maximum": series.max()
            }

            return (
                all(
                    close_enough(stats[key], value)
                    for key, value in expected_stats.items()
                )
                and stats["sample_size"] == len(series)
            )

        elif operation == "groupby":

            expected_data = (
                df.groupby(group)[y]
                .agg(agg)
                .reset_index()
            )

            actual_data = result["data"][[group, y]]

            if expected.get("sort_order") == "descending":

                if not actual_data[y].is_monotonic_decreasing:
                    return False

            pd.testing.assert_frame_equal(
                actual_data.sort_values(group)
                .reset_index(drop=True),

                expected_data.sort_values(group)
                .reset_index(drop=True),

                check_dtype=False,
                rtol=1e-6,
                atol=1e-8
            )

            return True

        elif operation == "trend":

            temp = df[[x, y]].copy()

            temp[x] = pd.to_datetime(
                temp[x],
                errors="coerce"
            )

            expected_data = (
                temp.dropna()
                .groupby(x)[y]
                .agg(agg)
                .reset_index()
                .sort_values(x)
            )

            actual_data = result["data"][[x, y]]

            pd.testing.assert_frame_equal(
                actual_data.reset_index(drop=True),
                expected_data.reset_index(drop=True),
                check_dtype=False,
                rtol=1e-6,
                atol=1e-8
            )

            return True

        elif operation == "comparison":

            clean = df[[x, y]].dropna()

            expected_summary = (
                clean.groupby(x)[y]
                .agg(["mean", "median", "min", "max", "count"])
                .reset_index()
            )

            actual_summary = pd.DataFrame(
                stats["group_summary"]
            )

            pd.testing.assert_frame_equal(
                actual_summary.sort_values(x)
                .reset_index(drop=True),

                expected_summary.sort_values(x)
                .reset_index(drop=True),

                check_dtype=False,
                rtol=1e-6,
                atol=1e-8
            )

            return True

    except (KeyError, ValueError, AssertionError, TypeError):

        return False

    return False


def run_case(df, profile, expected, config):

    start = time.perf_counter()

    feedback = ""
    error_history = []

    plan = None
    result = None
    figure = None

    success = False
    attempts = 0
    first_attempt_valid = False

    for attempt in range(config["max_attempts"]):

        attempts += 1

        result = None
        figure = None

        try:

            plan = generate_plan(
                expected["question"],
                profile,
                feedback,
                use_rag=config["use_rag"]
            )

            errors = validate_plan(plan, df)

            if attempt == 0:

                first_attempt_valid = not errors

            if config["use_validation"] and errors:

                feedback = (
                    "Plan validation failed:\n"
                    + "\n".join(errors)
                )

                error_history.extend(errors)

                continue

            result = execute_analysis(df, plan)

            if config["use_validation"]:

                errors = validate_result(plan, result)

                if errors:

                    feedback = (
                        "Result validation failed:\n"
                        + "\n".join(errors)
                    )

                    error_history.extend(errors)

                    continue

            figure = generate_visualization(
                plan,
                result
            )

            success = True

            break

        except Exception as e:

            feedback = str(e)

            error_history.append(feedback)

    elapsed = time.perf_counter() - start

    plan_scores = {
        "operation_correct": False,
        "chart_correct": False,
        "columns_correct": False,
        "aggregation_correct": False,
        "sort_correct": False,
        "plan_correct": False
    }

    if plan is not None:

        plan_scores = compare_plan(
            plan,
            expected
        )

    numerical_correct = (
        success
        and check_numerical_result(
            df,
            expected,
            result
        )
    )

    visualization_correct = (
        success
        and plan_scores["chart_correct"]
        and (
            figure is not None
            if expected["chart_type"] != "none"
            else figure is None
        )
    )

    return {
        "id": expected["id"],
        "question": expected["question"],
        "success": success,
        "attempts": attempts,
        "first_attempt_valid": first_attempt_valid,
        "recovered": success and attempts > 1,
        "elapsed_seconds": round(elapsed, 3),
        "numerical_correct": numerical_correct,
        "visualization_correct": visualization_correct,
        "errors": error_history,
        "generated_plan": (
            plan.model_dump()
            if plan is not None else None
        ),
        **plan_scores
    }


def summarize(results):

    total = len(results)

    def percentage(field):

        return round(
            100 * sum(
                bool(row[field])
                for row in results
            ) / total,
            2
        )

    retries = [
        row for row in results
        if row["attempts"] > 1
    ]

    return {
        "total_questions": total,
        "success_rate": percentage("success"),
        "operation_accuracy": percentage(
            "operation_correct"
        ),
        "column_accuracy": percentage(
            "columns_correct"
        ),
        "chart_accuracy": percentage(
            "chart_correct"
        ),
        "plan_accuracy": percentage(
            "plan_correct"
        ),
        "numerical_accuracy": percentage(
            "numerical_correct"
        ),
        "visualization_accuracy": percentage(
            "visualization_correct"
        ),
        "first_attempt_validity": percentage(
            "first_attempt_valid"
        ),
        "average_attempts": round(
            sum(row["attempts"] for row in results)
            / total,
            2
        ),
        "retried_cases": len(retries),
        "recovered_cases": sum(
            row["recovered"]
            for row in retries
        ),
        "recovery_rate": (
            round(
                100 * sum(
                    row["recovered"]
                    for row in retries
                ) / len(retries),
                2
            )
            if retries else None
        ),
        "average_execution_seconds": round(
            sum(
                row["elapsed_seconds"]
                for row in results
            ) / total,
            3
        )
    }


def main():

    df = pd.read_csv(
        ROOT / "datasets" / "sales.csv"
    )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    profile = profile_dataset(df)

    with open(EVAL_DIR / "questions.json") as file:

        questions = json.load(file)

    report = {}

    for name, config in CONFIGURATIONS.items():

        print("\n" + "=" * 60)
        print(f"Configuration: {name}")
        print("=" * 60)

        results = []

        for expected in questions:

            outcome = run_case(
                df,
                profile,
                expected,
                config
            )

            results.append(outcome)

            status = (
                "PASS"
                if (
                    outcome["success"]
                    and outcome["plan_correct"]
                    and outcome["numerical_correct"]
                    and outcome["visualization_correct"]
                )
                else "FAIL"
            )

            print(
                f"[{status}] "
                f"Question {outcome['id']} | "
                f"Attempts: {outcome['attempts']} | "
                f"{outcome['elapsed_seconds']}s"
            )

        summary = summarize(results)

        report[name] = {
            "configuration": config,
            "summary": summary,
            "results": results
        }

        # Save after each configuration.
        with open(
            EVAL_DIR / "results.json", "w"
        ) as file:

            json.dump(
                report,
                file,
                indent=2
            )

        print(json.dumps(summary, indent=2))

    print("\nBenchmark complete.")

    print(
        pd.DataFrame({
            name: data["summary"]
            for name, data in report.items()
        }).to_string()
    )

    print("\nResults saved to evaluation/results.json")


if __name__ == "__main__":

    main()