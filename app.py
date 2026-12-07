import streamlit as st
import pandas as pd

from tools.profiler import profile_dataset
from workflow import run_analysis


st.set_page_config(
    page_title="VisGen",
    page_icon="📊",
    layout="wide"
)

st.title("VisGen")

st.subheader(
    "Self-Correcting Generative AI Data Analyst"
)

st.markdown(
    "Transform raw datasets into verified "
    "visualizations and statistical insights."
)

uploaded_file = st.file_uploader(
    "Upload a CSV dataset",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        df = pd.read_csv(uploaded_file)

        if df.empty:
            st.warning("The dataset is empty.")
            st.stop()

        profile = profile_dataset(df)

        st.success("Dataset successfully loaded.")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Rows", len(df))
        col2.metric("Columns", len(df.columns))

        col3.metric(
            "Missing Values",
            int(df.isna().sum().sum())
        )

        col4.metric(
            "Duplicates",
            profile["duplicate_rows"]
        )

        tab1, tab2, tab3, tab4 = st.tabs([
            "Data Preview",
            "Column Analysis",
            "Dataset Profile",
            "AI Analysis"
        ])

        with tab1:

            st.dataframe(
                df.head(100),
                use_container_width=True
            )

        with tab2:

            column = st.selectbox(
                "Select a column",
                df.columns
            )

            st.json(profile["columns"][column])

        with tab3:

            st.json(profile)

        with tab4:

            st.header("AI Data Analysis")

            question = st.text_area(
                "What would you like to investigate?",
                placeholder=(
                    "Which product category generates "
                    "the most revenue?"
                )
            )

            if st.button("Run Analysis", type="primary"):

                if not question.strip():

                    st.warning("Please enter a question.")

                else:

                    try:

                        with st.spinner(
                            "Running verified AI workflow..."
                        ):

                            output = run_analysis(
                                question,
                                df,
                                profile
                            )

                        if output["status"] == "complete":

                            st.success(
                                "Analysis passed validation."
                            )

                            plan = output["plan"]
                            result = output["result"]
                            figure = output["figure"]

                            col1, col2, col3 = st.columns(3)

                            col1.metric(
                                "Planning Attempts",
                                output["attempts"]
                            )

                            col2.metric(
                                "Errors Detected",
                                len(output["error_history"])
                            )

                            col3.metric(
                                "Validation",
                                "Passed"
                            )

                            st.subheader(plan.title)
                            st.write(plan.explanation)

                            if figure is not None:

                                st.plotly_chart(
                                    figure,
                                    use_container_width=True
                                )

                            st.subheader("Statistical Results")

                            for key, value in (
                                result["statistics"].items()
                            ):

                                label = key.replace(
                                    "_", " "
                                ).title()

                                if isinstance(value, float):

                                    st.write(
                                        f"**{label}:** "
                                        f"{value:,.4f}"
                                    )

                                elif isinstance(value, list):

                                    st.write(f"**{label}**")
                                    st.dataframe(value)

                                else:

                                    st.write(
                                        f"**{label}:** {value}"
                                    )

                            with st.expander("Computed Data"):

                                st.dataframe(
                                    result["data"],
                                    use_container_width=True
                                )

                            with st.expander(
                                "AI-Generated Analysis Plan"
                            ):

                                st.json(plan.model_dump())

                        else:

                            st.error(
                                "Unable to generate "
                                "a valid analysis."
                            )

                            for error in output["errors"]:
                                st.write(error)

                        with st.expander(
                            "LangGraph Execution Trace",
                            expanded=True
                        ):

                            for event in output["trace"]:
                                st.write(event)

                        if output["error_history"]:

                            with st.expander(
                                "Self-Correction History"
                            ):

                                for error in output["error_history"]:
                                    st.write(error)

                    except Exception as e:

                        st.error(
                            f"Workflow failed: {e}"
                        )

    except Exception as e:

        st.error(
            f"Unable to load dataset: {e}"
        )