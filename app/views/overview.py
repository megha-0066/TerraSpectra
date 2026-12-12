import streamlit as st
import pandas as pd
import plotly.express as px

from app.components.header import render_header, render_hero


def get_spectral_columns(df):
    vnir = [
        col for col in df.columns
        if str(col).upper().startswith("VNIR_")
    ]

    swir = [
        col for col in df.columns
        if str(col).upper().startswith("SWIR_")
    ]

    return vnir, swir


def get_label_column(df):
    possible_names = [
        "Treatment",
        "Disease",
        "Health",
        "Status",
        "Class",
        "Label",
        "Category"
    ]

    column_lookup = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for name in possible_names:
        if name.lower() in column_lookup:
            return column_lookup[name.lower()]

    return None


def render():

    render_header(
        "Crop Intelligence Dashboard",
        "Your central workspace for hyperspectral crop health analytics."
    )

    render_hero(
        "WELCOME TO TERRASPECTRA",
        "See Beyond the Visible. Understand Crop Health.",
        "Explore hyperspectral signatures, analyse crop health patterns "
        "and use artificial intelligence to support agricultural disease classification."
    )

    st.markdown("### Platform Overview")

    df = st.session_state.get("hyperspectral_df")

    if df is None or df.empty:

        st.info(
            "No dataset is currently available. "
            "Upload a CSV from the Disease Detection page "
            "to view live dataset statistics."
        )

        st.markdown("### Dashboard Features")

        col1, col2, col3 = st.columns(3)

        col1.info("**Dataset Analysis**\n\nInspect uploaded crop datasets.")
        col2.info("**Spectral Intelligence**\n\nExplore VNIR and SWIR features.")
        col3.info("**Model Evaluation**\n\nReview genuine model performance results.")

        st.caption(
            "Dashboard statistics will appear here after a dataset is uploaded."
        )

        return

    # Dataset statistics
    total_samples = len(df)
    total_features = len(df.columns)

    vnir_columns, swir_columns = get_spectral_columns(df)

    total_spectral = len(vnir_columns) + len(swir_columns)

    total_cells = total_samples * total_features
    missing_values = int(df.isna().sum().sum())
    duplicate_records = int(df.duplicated().sum())

    completeness = (
        ((total_cells - missing_values) / total_cells) * 100
        if total_cells else 0
    )

    # Dataset information
    st.success(
        "Active dataset: "
        + st.session_state.get("hyperspectral_filename", "Uploaded dataset")
    )

    st.markdown("### Dataset Statistics")

    metric_columns = st.columns(4)

    metrics = [
        ("Total Samples", f"{total_samples:,}"),
        ("Total Features", f"{total_features:,}"),
        ("VNIR Features", f"{len(vnir_columns):,}"),
        ("SWIR Features", f"{len(swir_columns):,}")
    ]

    for col, (label, value) in zip(metric_columns, metrics):
        col.metric(label, value)

    metric_columns = st.columns(4)

    metric_columns[0].metric(
        "Data Completeness",
        f"{completeness:.2f}%"
    )

    metric_columns[1].metric(
        "Missing Values",
        f"{missing_values:,}"
    )

    metric_columns[2].metric(
        "Duplicate Records",
        f"{duplicate_records:,}"
    )

    metric_columns[3].metric(
        "Spectral Features",
        f"{total_spectral:,}"
    )

    st.progress(float(completeness / 100))

    st.caption(
        "All statistics above are calculated from the currently uploaded dataset."
    )

    st.markdown("---")
    st.markdown("### Spectral Intelligence")

    numeric_df = df.select_dtypes(include="number")

    if vnir_columns or swir_columns:

        spectral_columns = vnir_columns + swir_columns

        available_spectral = [
            col for col in spectral_columns
            if col in numeric_df.columns
        ]

        if available_spectral:

            spectral_means = numeric_df[available_spectral].mean()

            spectral_data = pd.DataFrame({
                "Spectral Feature": spectral_means.index,
                "Mean Value": spectral_means.values
            }).dropna()

            if not spectral_data.empty:

                spectral_data["Region"] = spectral_data[
                    "Spectral Feature"
                ].apply(
                    lambda x: "VNIR"
                    if str(x).upper().startswith("VNIR_")
                    else "SWIR"
                )

                fig = px.line(
                    spectral_data,
                    x="Spectral Feature",
                    y="Mean Value",
                    color="Region",
                    markers=True,
                    title="Average Spectral Feature Values"
                )

                fig.update_layout(
                    xaxis_title="Spectral Features",
                    yaxis_title="Average Value",
                    hovermode="x unified"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:
                st.warning(
                    "Spectral columns were detected, "
                    "but no valid numeric measurements are available."
                )

        else:
            st.info(
                "VNIR and SWIR columns were detected, "
                "but their values are not numeric."
            )

    else:
        st.info(
            "No VNIR_ or SWIR_ spectral columns were detected "
            "in the uploaded dataset."
        )

    st.markdown("---")
    st.markdown("### Sample Distribution")

    label_column = get_label_column(df)

    if label_column:

        label_counts = (
            df[label_column]
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .reset_index()
        )

        label_counts.columns = ["Category", "Samples"]

        fig = px.pie(
            label_counts,
            names="Category",
            values="Samples",
            hole=0.45,
            title=f"Distribution by {label_column}"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "This chart shows the actual category distribution. "
            "Categories are not automatically assumed to represent "
            "healthy or diseased samples."
        )

    else:
        st.info(
            "No recognised sample-label column was found. "
            "Add a suitable label column to view category distribution."
        )

    st.markdown("---")
    st.markdown("### Data Quality Overview")

    quality_col1, quality_col2 = st.columns(2)

    with quality_col1:

        st.metric(
            "Missing Data",
            f"{missing_values:,}"
        )

        st.metric(
            "Missing Data Percentage",
            f"{100 - completeness:.2f}%"
        )

    with quality_col2:

        st.metric(
            "Duplicate Records",
            f"{duplicate_records:,}"
        )

        st.metric(
            "Unique Records",
            f"{total_samples - duplicate_records:,}"
        )

    st.markdown("---")
    st.markdown("### Model Evaluation")

    st.info(
        "Model accuracy is currently unavailable. "
        "Upload actual model predictions in the Model Performance module "
        "to calculate evaluation metrics."
    )

    st.markdown("---")
    st.markdown("### Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.caption(
        "TerraSpectra Overview Dashboard | "
        "Statistics and visualisations are generated from uploaded data. "
        "No artificial model performance values are displayed."
    )
