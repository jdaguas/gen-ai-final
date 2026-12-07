import streamlit as st
import pandas as pd

from tools.profiler import profile_dataset
from agents.planner import generate_plan
from tools.statistics import execute_analysis
from tools.visualization import generate_visualization


st.set_page_config(
    page_title="VisGen",
    page_icon="📊",
    layout="wide"
)

st.title("VisGen")
st.subheader("Generative AI Data Analysis Engine")

st.markdown(
    "Transform raw datasets into interactive "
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

        col1.metric("Rows", profile["row_count"])
        col2.metric("Columns", profile["column_count"])

        col3.metric(
            "Missing Values",
            int(df.isna().sum().sum())
        )

        col4.metric(
            "Duplicate Rows",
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

            if st.button(
                "Run Analysis",
                type="primary"
            ):

                if not question.strip():

                    st.warning(
                        "Please enter a question."
                    )

                else:

                    try:

                        with st.status(
                            "Analyzing dataset...",
                            expanded=True
                        ) as status:

                            st.write(
                                "Generating analysis plan..."
                            )

                            plan = generate_plan(
                                question,
                                profile
                            )

                            st.write(
                                "Executing statistical analysis..."
                            )

                            result = execute_analysis(
                                df,
                                plan
                            )

                            st.write(
                                "Generating visualization..."
                            )

                            fig = generate_visualization(
                                plan,
                                result
                            )

                            status.update(
                                label="Analysis complete!",
                                state="complete",
                                expanded=False
                            )

                        st.subheader(plan.title)

                        st.write(plan.explanation)

                        if fig is not None:

                            st.plotly_chart(
                                fig,
                                use_container_width=True
                            )

                        st.subheader(
                            "Statistical Results"
                        )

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

                        with st.expander(
                            "Computed Data"
                        ):

                            st.dataframe(
                                result["data"],
                                use_container_width=True
                            )

                        with st.expander(
                            "AI-Generated Analysis Plan"
                        ):

                            st.json(plan.model_dump())

                    except Exception as e:

                        st.error(
                            f"Analysis failed: {e}"
                        )

    except Exception as e:

        st.error(
            f"Unable to load dataset: {e}"
        )