import re
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from app.components.header import render_header, render_hero


def get_wavelength(column):
    numbers = re.findall(r"\d+(?:\.\d+)?", str(column))
    return float(numbers[-1]) if numbers else None


def render():

    render_header(
        "Spectral Analysis",
        "Explore spectral patterns from uploaded hyperspectral data."
    )

    render_hero(
        "SPECTRAL INTELLIGENCE",
        "Understand What the Eye Cannot See.",
        "Explore VNIR and SWIR measurements from your uploaded dataset."
    )

    df = st.session_state.get("hyperspectral_df")

    if df is None:
        st.warning(
            "No dataset available. Upload a CSV first in Disease Detection."
        )
        return

    st.success(
        f"Using dataset: "
        f"{st.session_state.get('hyperspectral_filename', 'Uploaded CSV')}"
    )

    spectral_columns = [
        col for col in df.columns
        if str(col).upper().startswith(("VNIR_", "SWIR_"))
        and pd.to_numeric(df[col], errors="coerce").notna().any()
    ]

    if not spectral_columns:
        st.warning("No numeric VNIR or SWIR columns found.")
        return

    vnir_columns = [
        col for col in spectral_columns
        if str(col).upper().startswith("VNIR_")
    ]

    swir_columns = [
        col for col in spectral_columns
        if str(col).upper().startswith("SWIR_")
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric("Spectral Features", len(spectral_columns))
    col2.metric("VNIR Features", len(vnir_columns))
    col3.metric("SWIR Features", len(swir_columns))

    band = st.selectbox(
        "Select spectral region",
        ["All", "VNIR", "SWIR"]
    )

    if band == "VNIR":
        selected_columns = vnir_columns
    elif band == "SWIR":
        selected_columns = swir_columns
    else:
        selected_columns = spectral_columns

    if not selected_columns:
        st.warning("No columns available for this region.")
        return

    selected_columns = sorted(
        selected_columns,
        key=lambda column: (
            get_wavelength(column) is None,
            get_wavelength(column) or 0,
            str(column)
        )
    )

    chosen_columns = st.multiselect(
        "Select spectral columns",
        selected_columns,
        default=selected_columns[:min(30, len(selected_columns))]
    )

    if not chosen_columns:
        st.info("Select at least one spectral column.")
        return

    numeric_data = df[chosen_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Spectral data quality
    st.markdown("---")
    st.markdown("## Spectral Data Quality")

    missing_counts = numeric_data.isna().sum()
    valid_counts = numeric_data.notna().sum()

    quality_report = pd.DataFrame({
        "Spectral Feature": chosen_columns,
        "Valid Samples": valid_counts.values,
        "Missing Values": missing_counts.values,
        "Missing Percentage": (
            missing_counts.values / len(df) * 100
        ).round(2)
    })

    quality_col1, quality_col2 = st.columns(2)

    quality_col1.metric(
        "Total Valid Measurements",
        f"{int(valid_counts.sum()):,}"
    )

    quality_col2.metric(
        "Total Missing Measurements",
        f"{int(missing_counts.sum()):,}"
    )

    st.dataframe(
        quality_report,
        use_container_width=True
    )

    # Spectral signature
    average_values = numeric_data.mean()

    st.markdown("---")
    st.markdown("## Dataset-Based Spectral Signature")

    plot_data = pd.DataFrame({
        "Feature": chosen_columns,
        "Wavelength": [
            get_wavelength(column) for column in chosen_columns
        ],
        "Mean Reflectance": average_values.values
    })

    if plot_data["Wavelength"].notna().all():
        plot_data = plot_data.sort_values("Wavelength")
        x_values = plot_data["Wavelength"]
        y_values = plot_data["Mean Reflectance"]
        x_title = "Wavelength (nm)"
    else:
        x_values = plot_data["Feature"]
        y_values = plot_data["Mean Reflectance"]
        x_title = "Spectral Feature"

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x_values,
        y=y_values,
        mode="lines+markers",
        name="Mean Spectral Signature",
        line=dict(color="#c5f36a", width=3),
        marker=dict(size=6),
        connectgaps=False
    ))

    fig.update_layout(
        paper_bgcolor="#14231a",
        plot_bgcolor="#14231a",
        font=dict(color="#b5c7b8"),
        height=450,
        xaxis_title=x_title,
        yaxis_title="Mean Reflectance / Feature Value",
        xaxis=dict(gridcolor="#293d30"),
        yaxis=dict(gridcolor="#293d30"),
        margin=dict(l=30, r=20, t=30, b=40)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Mean values are calculated from available numeric measurements. "
        "This visualization does not represent an ML disease prediction."
    )


    # Individual Sample Analysis
    st.markdown("---")
    st.markdown("## Individual Sample Analysis")

    st.write(
        "Select an individual crop sample to inspect its spectral "
        "signature and compare it with the dataset average."
    )

    sample_position = st.selectbox(
        "Select Crop Sample",
        options=list(range(len(df))),
        format_func=lambda position: (
            f"Sample {position + 1} | Dataset Row: {df.index[position]}"
        ),
        key="individual_sample_selector"
    )

    sample = df.iloc[sample_position]

    st.markdown("### Selected Sample Information")

    # Display non-spectral metadata
    metadata_columns = [
        col for col in df.columns
        if col not in spectral_columns
    ]

    if metadata_columns:
        metadata = pd.DataFrame({
            "Attribute": metadata_columns,
            "Value": [
                str(sample[col]) if pd.notna(sample[col]) else "Missing"
                for col in metadata_columns
            ]
        })

        st.dataframe(
            metadata,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No additional metadata columns are available.")

    # Individual sample measurements
    sample_values = pd.to_numeric(
        sample[chosen_columns],
        errors="coerce"
    )

    dataset_means = numeric_data.mean()

    comparison = pd.DataFrame({
        "Spectral Feature": chosen_columns,
        "Sample Value": sample_values.values,
        "Dataset Average": dataset_means.values
    })

    comparison["Difference"] = (
        comparison["Sample Value"] - comparison["Dataset Average"]
    )

    valid_comparison = comparison.dropna(
        subset=["Sample Value", "Dataset Average"]
    )

    sample_col1, sample_col2, sample_col3 = st.columns(3)

    sample_col1.metric(
        "Valid Measurements",
        f"{int(sample_values.notna().sum()):,}"
    )

    sample_col2.metric(
        "Missing Measurements",
        f"{int(sample_values.isna().sum()):,}"
    )

    sample_col3.metric(
        "Average Sample Value",
        (
            f"{sample_values.mean():.4f}"
            if sample_values.notna().any()
            else "Unavailable"
        )
    )

    # Individual spectral signature comparison
    st.markdown("### Individual vs Dataset Average")

    if valid_comparison.empty:
        st.warning(
            "No valid measurements are available for this sample "
            "and the selected spectral features."
        )
    else:
        comparison["Wavelength"] = comparison[
            "Spectral Feature"
        ].apply(get_wavelength)

        if comparison["Wavelength"].notna().all():
            comparison = comparison.sort_values("Wavelength")
            x_values = comparison["Wavelength"]
            x_title = "Wavelength (nm)"
        else:
            x_values = comparison["Spectral Feature"]
            x_title = "Spectral Feature"

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=x_values,
            y=comparison["Sample Value"],
            mode="lines+markers",
            name="Selected Sample",
            line=dict(color="#c5f36a", width=3),
            connectgaps=False
        ))

        fig.add_trace(go.Scatter(
            x=x_values,
            y=comparison["Dataset Average"],
            mode="lines+markers",
            name="Dataset Average",
            line=dict(color="#55aaff", width=2, dash="dash"),
            connectgaps=False
        ))

        fig.update_layout(
            paper_bgcolor="#14231a",
            plot_bgcolor="#14231a",
            font=dict(color="#b5c7b8"),
            height=450,
            xaxis_title=x_title,
            yaxis_title="Spectral Feature Value",
            xaxis=dict(gridcolor="#293d30"),
            yaxis=dict(gridcolor="#293d30"),
            legend=dict(orientation="h", y=1.12),
            margin=dict(l=30, r=20, t=50, b=40)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Individual sample statistics
    st.markdown("### Individual Sample Statistics")

    if sample_values.notna().any():
        statistics = sample_values.describe().to_frame(
            name="Sample Statistics"
        )

        st.dataframe(
            statistics.round(4),
            use_container_width=True
        )
    else:
        st.info("No valid numeric measurements are available.")

    # Download individual sample report
    st.markdown("### Download Individual Sample Report")

    report_data = comparison.drop(
        columns=["Wavelength"],
        errors="ignore"
    )

    report_csv = report_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Sample Analysis Report",
        data=report_csv,
        file_name=f"terraspectra_sample_{sample_position + 1}_report.csv",
        mime="text/csv",
        key="individual_sample_download"
    )

    st.caption(
        "This analysis compares actual sample measurements with dataset "
        "averages. It does not generate disease predictions."
    )

    # Individual Sample Analysis
    st.markdown("---")
    st.markdown("## Individual Sample Analysis")

    st.write(
        "Select an individual crop sample to inspect its spectral "
        "signature and compare it with the dataset average."
    )

    sample_position = st.selectbox(
        "Select Crop Sample",
        options=list(range(len(df))),
        format_func=lambda position: (
            f"Sample {position + 1} | Dataset Row: {df.index[position]}"
        ),
        key="individual_sample_selector"
    )

    sample = df.iloc[sample_position]

    st.markdown("### Selected Sample Information")

    # Display non-spectral metadata
    metadata_columns = [
        col for col in df.columns
        if col not in spectral_columns
    ]

    if metadata_columns:
        metadata = pd.DataFrame({
            "Attribute": metadata_columns,
            "Value": [
                str(sample[col]) if pd.notna(sample[col]) else "Missing"
                for col in metadata_columns
            ]
        })

        st.dataframe(
            metadata,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No additional metadata columns are available.")

    # Individual sample measurements
    sample_values = pd.to_numeric(
        sample[chosen_columns],
        errors="coerce"
    )

    dataset_means = numeric_data.mean()

    comparison = pd.DataFrame({
        "Spectral Feature": chosen_columns,
        "Sample Value": sample_values.values,
        "Dataset Average": dataset_means.values
    })

    comparison["Difference"] = (
        comparison["Sample Value"] - comparison["Dataset Average"]
    )

    valid_comparison = comparison.dropna(
        subset=["Sample Value", "Dataset Average"]
    )

    sample_col1, sample_col2, sample_col3 = st.columns(3)

    sample_col1.metric(
        "Valid Measurements",
        f"{int(sample_values.notna().sum()):,}"
    )

    sample_col2.metric(
        "Missing Measurements",
        f"{int(sample_values.isna().sum()):,}"
    )

    sample_col3.metric(
        "Average Sample Value",
        (
            f"{sample_values.mean():.4f}"
            if sample_values.notna().any()
            else "Unavailable"
        )
    )

    # Individual spectral signature comparison
    st.markdown("### Individual vs Dataset Average")

    if valid_comparison.empty:
        st.warning(
            "No valid measurements are available for this sample "
            "and the selected spectral features."
        )
    else:
        comparison["Wavelength"] = comparison[
            "Spectral Feature"
        ].apply(get_wavelength)

        if comparison["Wavelength"].notna().all():
            comparison = comparison.sort_values("Wavelength")
            x_values = comparison["Wavelength"]
            x_title = "Wavelength (nm)"
        else:
            x_values = comparison["Spectral Feature"]
            x_title = "Spectral Feature"

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=x_values,
            y=comparison["Sample Value"],
            mode="lines+markers",
            name="Selected Sample",
            line=dict(color="#c5f36a", width=3),
            connectgaps=False
        ))

        fig.add_trace(go.Scatter(
            x=x_values,
            y=comparison["Dataset Average"],
            mode="lines+markers",
            name="Dataset Average",
            line=dict(color="#55aaff", width=2, dash="dash"),
            connectgaps=False
        ))

        fig.update_layout(
            paper_bgcolor="#14231a",
            plot_bgcolor="#14231a",
            font=dict(color="#b5c7b8"),
            height=450,
            xaxis_title=x_title,
            yaxis_title="Spectral Feature Value",
            xaxis=dict(gridcolor="#293d30"),
            yaxis=dict(gridcolor="#293d30"),
            legend=dict(orientation="h", y=1.12),
            margin=dict(l=30, r=20, t=50, b=40)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Individual sample statistics
    st.markdown("### Individual Sample Statistics")

    if sample_values.notna().any():
        statistics = sample_values.describe().to_frame(
            name="Sample Statistics"
        )

        st.dataframe(
            statistics.round(4),
            use_container_width=True
        )
    else:
        st.info("No valid numeric measurements are available.")

    # Download individual sample report
    st.markdown("### Download Individual Sample Report")

    report_data = comparison.drop(
        columns=["Wavelength"],
        errors="ignore"
    )

    report_csv = report_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Sample Analysis Report",
        data=report_csv,
        file_name=f"terraspectra_sample_{sample_position + 1}_report.csv",
        mime="text/csv",
        key="individual_sample_download"
    )

    st.caption(
        "This analysis compares actual sample measurements with dataset "
        "averages. It does not generate disease predictions."
    )
    # Statistical analysis
    st.markdown("---")
    st.markdown("## Advanced Spectral Statistics")

    statistics = numeric_data.describe().T.reset_index()
    statistics = statistics.rename(
        columns={"index": "Spectral Feature"}
    )

    statistics = statistics.rename(columns={
        "count": "Valid Samples",
        "mean": "Mean",
        "std": "Standard Deviation",
        "min": "Minimum",
        "25%": "25th Percentile",
        "50%": "Median",
        "75%": "75th Percentile",
        "max": "Maximum"
    })

    st.dataframe(
        statistics.round(4),
        use_container_width=True
    )

    # Downloadable report
    st.markdown("---")
    st.markdown("## Export Spectral Analysis Report")

    downloadable_report = quality_report.merge(
        statistics,
        on="Spectral Feature",
        how="left"
    )

    csv_data = downloadable_report.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Spectral Analysis Report",
        data=csv_data,
        file_name="terraspectra_spectral_analysis_report.csv",
        mime="text/csv"
    )


