from langgraph.graph import StateGraph, START, END

from state import AnalysisState

from agents.planner import generate_plan

from tools.statistics import execute_analysis
from tools.visualization import generate_visualization
from tools.validator import validate_plan, validate_result

from agents.interpreter import interpret_results

def record_failure(state, stage, errors):

    feedback = (
        f"Failure during {stage}:\n"
        + "\n".join(errors)
    )

    return {
        "errors": errors,
        "feedback": feedback,
        "error_history": (
            state.get("error_history", []) + errors
        ),
        "status": "retry",
        "trace": state.get("trace", []) + [
            feedback
        ]
    }


def planner_node(state: AnalysisState):

    attempts = state.get("attempts", 0) + 1

    trace = state.get("trace", []) + [
        f"Planning attempt {attempts}"
    ]

    try:

        plan = generate_plan(
            state["question"],
            state["profile"],
            state.get("feedback", "")
        )

        return {
            "plan": plan,
            "attempts": attempts,
            "errors": [],
            "result": None,
            "figure": None,
            "status": "planned",
            "trace": trace
        }

    except Exception as e:

        return {
            "plan": None,
            "result": None,
            "figure": None,
            "attempts": attempts,
            "errors": [str(e)],
            "error_history": (
                state.get("error_history", []) + [str(e)]
            ),
            "status": "failed",
            "trace": trace + [
                f"Planning failed: {e}"
            ]
        }


def validate_plan_node(state: AnalysisState):

    errors = validate_plan(
        state["plan"],
        state["dataframe"]
    )

    if errors:

        return record_failure(
            state,
            "plan validation",
            errors
        )

    return {
        "status": "valid",
        "trace": state["trace"] + [
            "Analysis plan passed validation."
        ]
    }


def execute_node(state: AnalysisState):

    try:

        result = execute_analysis(
            state["dataframe"],
            state["plan"]
        )

        return {
            "result": result,
            "status": "executed",
            "trace": state["trace"] + [
                "Statistical analysis executed successfully."
            ]
        }

    except Exception as e:

        return record_failure(
            state,
            "execution",
            [str(e)]
        )


def validate_result_node(state: AnalysisState):

    errors = validate_result(
        state["plan"],
        state["result"]
    )

    if errors:

        return record_failure(
            state,
            "result validation",
            errors
        )

    return {
        "status": "valid",
        "trace": state["trace"] + [
            "Computed results passed validation."
        ]
    }


def visualization_node(state: AnalysisState):

    try:

        figure = generate_visualization(
            state["plan"],
            state["result"]
        )

        return {
            "figure": figure,
            "status": "complete",
            "trace": state["trace"] + [
                "Analysis and visualization completed."
            ]
        }

    except Exception as e:

        return record_failure(
            state,
            "visualization",
            [str(e)]
        )


def failure_node(state: AnalysisState):

    return {
        "status": "failed",
        "figure": None,
        "trace": state["trace"] + [
            "Workflow terminated without a valid result."
        ]
    }


# Conditional routing functions

def route_after_planning(state: AnalysisState):

    if state["status"] == "failed":
        return "failure"

    return "validate_plan"


def retry_or_continue(state, next_node):

    if not state.get("errors"):
        return next_node

    if state["attempts"] < state["max_attempts"]:
        return "planner"

    return "failure"


def route_after_plan_validation(state):

    return retry_or_continue(state, "execute")


def route_after_execution(state):

    return retry_or_continue(state, "validate_result")


def route_after_result_validation(state):

    return retry_or_continue(state, "visualize")


def route_after_visualization(state):

    return retry_or_continue(
        state,
        "interpret"
    )


# Build graph

def interpretation_node(state: AnalysisState):

    try:

        interpretation = interpret_results(
            state["question"],
            state["plan"],
            state["result"]
        )

        return {
            "interpretation": interpretation,
            "status": "complete",
            "trace": state["trace"] + [
                "AI interpretation generated."
            ]
        }

    except Exception as e:

        return {
            "interpretation": (
                "Interpretation unavailable. "
                "The computed results remain available."
            ),
            "status": "complete",
            "trace": state["trace"] + [
                f"Interpretation failed: {e}"
            ]
        }

def build_workflow():

    graph = StateGraph(AnalysisState)

    graph.add_node("planner", planner_node)

    graph.add_node(
        "validate_plan",
        validate_plan_node
    )

    graph.add_node("execute", execute_node)

    graph.add_node(
        "validate_result",
        validate_result_node
    )

    graph.add_node(
        "visualize",
        visualization_node
    )

    graph.add_node(
    "interpret",
    interpretation_node
)

    graph.add_node("failure", failure_node)

    graph.add_edge(START, "planner")

    graph.add_conditional_edges(
        "planner",
        route_after_planning,
        {
            "validate_plan": "validate_plan",
            "failure": "failure"
        }
    )

    graph.add_conditional_edges(
        "validate_plan",
        route_after_plan_validation,
        {
            "execute": "execute",
            "planner": "planner",
            "failure": "failure"
        }
    )

    graph.add_conditional_edges(
        "execute",
        route_after_execution,
        {
            "validate_result": "validate_result",
            "planner": "planner",
            "failure": "failure"
        }
    )

    graph.add_conditional_edges(
        "validate_result",
        route_after_result_validation,
        {
            "visualize": "visualize",
            "planner": "planner",
            "failure": "failure"
        }
    )

    graph.add_conditional_edges(
        "visualize",
        route_after_visualization,
        {
            "interpret": "interpret",
            "planner": "planner",
            "failure": "failure"
        }
    )

    graph.add_edge("interpret", END)
    graph.add_edge("failure", END)

    return graph.compile()


workflow = build_workflow()


def run_analysis(question, df, profile):

    initial_state = {
        "question": question,
        "dataframe": df,
        "profile": profile,
        "attempts": 0,
        "max_attempts": 3,
        "errors": [],
        "error_history": [],
        "feedback": "",
        "trace": [],
        "status": "started"
    }

    return workflow.invoke(initial_state)