import re
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.cluster import DBSCAN
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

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


    # Multi-Sample Spectral Comparison
    st.markdown("---")
    st.subheader("Multi-Sample Spectral Comparison")
    st.write("Compare the spectral signatures of multiple crop samples.")

    if len(df) < 2:
        st.warning("At least two samples are required for comparison.")
    else:
        def get_sample_label(position):
            sample_columns = ["Sample_ID", "Sample ID", "id"]
            for column in sample_columns:
                if column in df.columns:
                    return f"{position}: {df.iloc[position][column]}"
            return f"Sample {position + 1}"

        selected_samples = st.multiselect(
            "Select samples to compare (2ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã…â€œ10)",
            options=list(range(len(df))),
            default=list(range(min(2, len(df)))),
            format_func=get_sample_label,
            max_selections=10,
            key="multi_sample_selection"
        )

        comparison_region = st.selectbox(
            "Select spectral region",
            ["All", "VNIR", "SWIR"],
            key="multi_sample_region"
        )

        comparison_columns = [
            column for column in df.columns
            if str(column).startswith(("VNIR_", "SWIR_"))
        ]

        if comparison_region == "VNIR":
            comparison_columns = [
                column for column in comparison_columns
                if str(column).startswith("VNIR_")
            ]
        elif comparison_region == "SWIR":
            comparison_columns = [
                column for column in comparison_columns
                if str(column).startswith("SWIR_")
            ]

        comparison_columns = [
            column for column in comparison_columns
            if pd.to_numeric(df[column], errors="coerce").notna().any()
        ]

        comparison_columns = sorted(
            comparison_columns,
            key=lambda column: (
                get_wavelength(column)
                if get_wavelength(column) is not None
                else float("inf")
            )
        )

        if len(selected_samples) < 2:
            st.info("Please select at least two samples to compare.")
        elif not comparison_columns:
            st.warning("No suitable spectral columns found for this region.")
        else:
            comparison_data = (
                df.iloc[selected_samples][comparison_columns]
                .apply(pd.to_numeric, errors="coerce")
                .reset_index(drop=True)
            )

            comparison_data = comparison_data.dropna(axis=1, how="all")

            if comparison_data.empty or comparison_data.shape[1] == 0:
                st.warning("No valid spectral measurements available.")
            else:
                fig = go.Figure()

                wavelengths = [
                    get_wavelength(column)
                    if get_wavelength(column) is not None
                    else column
                    for column in comparison_data.columns
                ]

                for row_number, sample_position in enumerate(selected_samples):
                    sample_values = comparison_data.iloc[row_number]

                    fig.add_trace(go.Scatter(
                        x=wavelengths,
                        y=sample_values,
                        mode="lines+markers",
                        name=get_sample_label(sample_position),
                        connectgaps=False
                    ))

                fig.update_layout(
                    title="Spectral Signature Comparison",
                    xaxis_title="Wavelength (nm)",
                    yaxis_title="Reflectance / Spectral Value",
                    hovermode="x unified",
                    template="plotly_white",
                    legend_title="Selected Samples"
                )

                st.plotly_chart(fig, width="stretch")

                st.markdown("#### Comparison Data")
                comparison_table = comparison_data.copy()
                comparison_table.index = [
                    get_sample_label(position)
                    for position in selected_samples
                ]

                st.dataframe(comparison_table, width="stretch")

                csv_data = comparison_table.to_csv().encode("utf-8")

                st.download_button(
                    label="Download Comparison CSV",
                    data=csv_data,
                    file_name="multi_sample_spectral_comparison.csv",
                    mime="text/csv",
                    key="download_multi_sample_comparison"
                )


    # Spectral Normalization
    st.markdown("---")
    st.subheader("Spectral Normalization")
    st.write(
        "Normalize spectral measurements to compare spectral patterns "
        "across different crop samples."
    )

    normalization_region = st.selectbox(
        "Select spectral region for normalization",
        ["All", "VNIR", "SWIR"],
        key="normalization_region"
    )

    normalization_columns = [
        column for column in df.columns
        if str(column).startswith(("VNIR_", "SWIR_"))
    ]

    if normalization_region == "VNIR":
        normalization_columns = [
            column for column in normalization_columns
            if str(column).startswith("VNIR_")
        ]
    elif normalization_region == "SWIR":
        normalization_columns = [
            column for column in normalization_columns
            if str(column).startswith("SWIR_")
        ]

    normalization_columns = [
        column for column in normalization_columns
        if pd.to_numeric(df[column], errors="coerce").notna().any()
    ]

    normalization_columns = sorted(
        normalization_columns,
        key=lambda column: (
            get_wavelength(column)
            if get_wavelength(column) is not None
            else float("inf")
        )
    )

    if not normalization_columns:
        st.warning("No valid spectral columns found for normalization.")
    else:
        normalization_method = st.selectbox(
            "Choose normalization method",
            ["Min-Max Normalization", "Z-Score Standardization"],
            key="normalization_method"
        )

        raw_normalization_data = (
            df[normalization_columns]
            .apply(pd.to_numeric, errors="coerce")
            .reset_index(drop=True)
        )

        if normalization_method == "Min-Max Normalization":
            row_min = raw_normalization_data.min(axis=1)
            row_max = raw_normalization_data.max(axis=1)
            row_range = (row_max - row_min).replace(0, 1)

            normalized_data = raw_normalization_data.sub(
                row_min, axis=0
            ).div(row_range, axis=0)

        else:
            row_mean = raw_normalization_data.mean(axis=1)
            row_std = raw_normalization_data.std(axis=1, ddof=0)
            row_std = row_std.replace(0, 1)

            normalized_data = raw_normalization_data.sub(
                row_mean, axis=0
            ).div(row_std, axis=0)

        normalized_data = normalized_data.replace(
            [float("inf"), float("-inf")], float("nan")
        )

        def get_normalization_label(position):
            for column in ["Sample_ID", "Sample ID", "id"]:
                if column in df.columns:
                    return f"{position}: {df.iloc[position][column]}"
            return f"Sample {position + 1}"

        selected_normalization_samples = st.multiselect(
            "Select samples to visualize",
            options=list(range(len(df))),
            default=list(range(min(3, len(df)))),
            format_func=get_normalization_label,
            max_selections=10,
            key="normalization_samples"
        )

        if not selected_normalization_samples:
            st.info("Select at least one sample to view normalized spectra.")
        else:
            sample_position = st.selectbox(
                "Select sample for raw vs normalized comparison",
                options=selected_normalization_samples,
                format_func=get_normalization_label,
                key="normalization_single_sample"
            )

            wavelengths = [
                get_wavelength(column)
                if get_wavelength(column) is not None
                else column
                for column in normalization_columns
            ]

            fig_normalization = go.Figure()

            fig_normalization.add_trace(go.Scatter(
                x=wavelengths,
                y=raw_normalization_data.iloc[sample_position],
                mode="lines+markers",
                name="Raw Spectrum"
            ))

            fig_normalization.add_trace(go.Scatter(
                x=wavelengths,
                y=normalized_data.iloc[sample_position],
                mode="lines+markers",
                name="Normalized Spectrum"
            ))

            fig_normalization.update_layout(
                title=f"Raw vs Normalized Spectrum - {get_normalization_label(sample_position)}",
                xaxis_title="Wavelength (nm)",
                yaxis_title="Spectral Value",
                hovermode="x unified",
                template="plotly_white"
            )

            st.plotly_chart(fig_normalization, width="stretch")

            st.markdown("#### Normalized Spectral Data")

            display_data = normalized_data.iloc[
                selected_normalization_samples
            ].copy()

            display_data.index = [
                get_normalization_label(position)
                for position in selected_normalization_samples
            ]

            st.dataframe(display_data, width="stretch")

            normalized_csv = normalized_data.copy()
            normalized_csv.insert(
                0,
                "Sample",
                [get_normalization_label(i) for i in range(len(df))]
            )

            st.download_button(
                label="Download Normalized Dataset",
                data=normalized_csv.to_csv(index=False).encode("utf-8"),
                file_name="normalized_spectral_data.csv",
                mime="text/csv",
                key="download_normalized_spectral_data"
            )


    # Spectral Anomaly Detection
    st.markdown("---")
    st.subheader("Spectral Anomaly Detection")
    st.write(
        "Identify samples with unusual spectral patterns using "
        "the Isolation Forest machine learning algorithm."
    )

    anomaly_columns = [
        column for column in df.columns
        if str(column).startswith(("VNIR_", "SWIR_"))
    ]

    anomaly_region = st.selectbox(
        "Select spectral region for anomaly detection",
        ["All", "VNIR", "SWIR"],
        key="anomaly_region"
    )

    if anomaly_region == "VNIR":
        anomaly_columns = [
            column for column in anomaly_columns
            if str(column).startswith("VNIR_")
        ]
    elif anomaly_region == "SWIR":
        anomaly_columns = [
            column for column in anomaly_columns
            if str(column).startswith("SWIR_")
        ]

    anomaly_data = (
        df[anomaly_columns]
        .apply(pd.to_numeric, errors="coerce")
        if anomaly_columns else pd.DataFrame()
    )

    if anomaly_data.empty:
        st.warning("No spectral columns available for anomaly detection.")
    else:
        anomaly_data = anomaly_data.dropna(axis=1, how="all")

        valid_rows = anomaly_data.notna().any(axis=1)
        model_data = anomaly_data.loc[valid_rows].copy()

        if model_data.shape[0] < 3 or model_data.shape[1] == 0:
            st.warning(
                "At least three valid samples and one spectral feature "
                "are required for anomaly detection."
            )
        else:
            model_data = model_data.fillna(model_data.median())

            contamination = st.slider(
                "Expected proportion of anomalies (%)",
                min_value=1,
                max_value=20,
                value=5,
                key="anomaly_contamination"
            )

            if st.button(
                "Run Anomaly Detection",
                key="run_spectral_anomaly"
            ):
                anomaly_model = IsolationForest(
                    n_estimators=100,
                    contamination=contamination / 100,
                    random_state=42
                )

                predictions = anomaly_model.fit_predict(model_data)

                anomaly_scores = anomaly_model.decision_function(
                    model_data
                )

                anomaly_results = pd.DataFrame({
                    "Sample_Position": model_data.index,
                    "Anomaly_Status": [
                        "Anomaly" if prediction == -1 else "Normal"
                        for prediction in predictions
                    ],
                    "Anomaly_Score": anomaly_scores
                })

                for sample_column in ["Sample_ID", "Sample ID", "id"]:
                    if sample_column in df.columns:
                        anomaly_results.insert(
                            1,
                            "Sample_ID",
                            df.loc[
                                model_data.index, sample_column
                            ].values
                        )
                        break

                anomaly_results = anomaly_results.reset_index(drop=True)

                normal_count = int((predictions == 1).sum())
                anomaly_count = int((predictions == -1).sum())

                col1, col2, col3 = st.columns(3)

                col1.metric("Total Samples", len(predictions))
                col2.metric("Normal Samples", normal_count)
                col3.metric("Anomalous Samples", anomaly_count)

                st.markdown("#### Anomaly Detection Results")
                st.dataframe(
                    anomaly_results,
                    width="stretch"
                )

                fig_anomaly = go.Figure()

                for status, color_label in [
                    ("Normal", "Normal Samples"),
                    ("Anomaly", "Anomalous Samples")
                ]:
                    selected_results = anomaly_results[
                        anomaly_results["Anomaly_Status"] == status
                    ]

                    fig_anomaly.add_trace(go.Scatter(
                        x=selected_results["Sample_Position"],
                        y=selected_results["Anomaly_Score"],
                        mode="markers",
                        name=color_label,
                        marker={"size": 10},
                        text=selected_results["Anomaly_Status"],
                        hovertemplate=(
                            "Sample Position: %{x}<br>"
                            "Anomaly Score: %{y:.4f}<br>"
                            "Status: %{text}<extra></extra>"
                        )
                    ))

                fig_anomaly.update_layout(
                    title="Spectral Anomaly Score Distribution",
                    xaxis_title="Sample Position",
                    yaxis_title="Isolation Forest Decision Score",
                    template="plotly_white",
                    hovermode="closest"
                )

                st.plotly_chart(
                    fig_anomaly,
                    width="stretch"
                )

                anomaly_csv = anomaly_results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Anomaly Detection Results",
                    data=anomaly_csv,
                    file_name="spectral_anomaly_results.csv",
                    mime="text/csv",
                    key="download_spectral_anomaly"
                )

                st.info(
                    "Anomaly indicates an unusual spectral pattern. "
                    "It does not automatically indicate crop disease."
                )

            else:
                st.info(
                    "Choose the spectral region and contamination "
                    "percentage, then click Run Anomaly Detection."
                )

    # Spectral Correlation Analysis
    st.markdown("---")
    st.markdown("## Spectral Correlation Analysis")

    st.write(
        "Explore relationships between selected spectral wavelengths "
        "using Pearson correlation."
    )

    correlation_region = st.selectbox(
        "Correlation spectral region",
        ["All", "VNIR", "SWIR"],
        key="correlation_region"
    )

    if correlation_region == "VNIR":
        correlation_columns = [
            col for col in chosen_columns
            if str(col).upper().startswith("VNIR_")
        ]
    elif correlation_region == "SWIR":
        correlation_columns = [
            col for col in chosen_columns
            if str(col).upper().startswith("SWIR_")
        ]
    else:
        correlation_columns = chosen_columns.copy()

    correlation_data = df[correlation_columns].apply(
        pd.to_numeric,
        errors="coerce"
    ) if correlation_columns else pd.DataFrame()

    if not correlation_data.empty:
        correlation_data = correlation_data.dropna(axis=1, how="all")

        correlation_data = correlation_data.loc[
            :, correlation_data.nunique(dropna=True) > 1
        ]

    if len(correlation_data.columns) >= 2:
        correlation_matrix = correlation_data.corr(
            method="pearson",
            min_periods=2
        )

        correlation_matrix = correlation_matrix.dropna(
            axis=0,
            how="all"
        ).dropna(
            axis=1,
            how="all"
        )

        if len(correlation_matrix.columns) >= 2:
            fig_correlation = go.Figure(
                data=go.Heatmap(
                    z=correlation_matrix.values,
                    x=correlation_matrix.columns.tolist(),
                    y=correlation_matrix.index.tolist(),
                    colorscale="RdBu",
                    zmin=-1,
                    zmax=1,
                    zmid=0,
                    colorbar=dict(title="Correlation"),
                    hovertemplate=(
                        "Wavelength X: %{x}<br>"
                        "Wavelength Y: %{y}<br>"
                        "Correlation: %{z:.3f}<extra></extra>"
                    )
                )
            )

            fig_correlation.update_layout(
                title="Spectral Wavelength Correlation Heatmap",
                xaxis_title="Spectral Wavelength",
                yaxis_title="Spectral Wavelength",
                template="plotly_white",
                height=650
            )

            st.plotly_chart(
                fig_correlation,
                width="stretch"
            )

            st.markdown("### Correlation Matrix")

            st.dataframe(
                correlation_matrix.round(3),
                width="stretch"
            )

            matrix_csv = correlation_matrix.to_csv().encode("utf-8")

            st.download_button(
                label="Download Correlation Matrix",
                data=matrix_csv,
                file_name="spectral_correlation_matrix.csv",
                mime="text/csv",
                key="download_correlation_matrix"
            )

            st.markdown("### Highly Correlated Wavelength Pairs")

            correlation_threshold = st.slider(
                "Minimum absolute correlation",
                min_value=0.50,
                max_value=0.99,
                value=0.80,
                step=0.01,
                key="correlation_threshold"
            )

            correlation_pairs = []

            columns = correlation_matrix.columns.tolist()

            for i in range(len(columns)):
                for j in range(i + 1, len(columns)):
                    value = correlation_matrix.iloc[i, j]

                    if pd.notna(value) and abs(value) >= correlation_threshold:
                        correlation_pairs.append({
                            "Wavelength 1": columns[i],
                            "Wavelength 2": columns[j],
                            "Correlation": round(float(value), 4),
                            "Relationship": (
                                "Strong Positive"
                                if value > 0
                                else "Strong Negative"
                            )
                        })

            pairs_df = pd.DataFrame(
                correlation_pairs,
                columns=[
                    "Wavelength 1",
                    "Wavelength 2",
                    "Correlation",
                    "Relationship"
                ]
            )

            if not pairs_df.empty:
                pairs_df = pairs_df.sort_values(
                    by="Correlation",
                    key=lambda values: values.abs(),
                    ascending=False
                ).reset_index(drop=True)

                st.dataframe(
                    pairs_df,
                    width="stretch"
                )

                pairs_csv = pairs_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Correlated Wavelength Pairs",
                    data=pairs_csv,
                    file_name="highly_correlated_wavelength_pairs.csv",
                    mime="text/csv",
                    key="download_correlation_pairs"
                )
            else:
                st.info(
                    "No wavelength pairs meet the selected correlation threshold."
                )

            st.info(
                "Correlation measures the strength and direction of "
                "relationships between wavelengths. It does not establish "
                "causation or directly identify crop disease."
            )

        else:
            st.warning(
                "Not enough valid, varying spectral columns for correlation."
            )

    else:
        st.info(
            "Select at least two valid spectral columns with varying values "
            "to perform correlation analysis."
        )
    # PCA-Based Spectral Analysis
    st.markdown("---")
    st.markdown("## PCA-Based Spectral Analysis")

    st.write(
        "Explore spectral patterns using Principal Component Analysis (PCA). "
        "PCA reduces multiple wavelength measurements into fewer components."
    )

    pca_region = st.selectbox(
        "PCA Spectral Region",
        ["All", "VNIR", "SWIR"],
        key="pca_region"
    )

    if pca_region == "VNIR":
        pca_columns = [
            col for col in chosen_columns
            if str(col).upper().startswith("VNIR_")
        ]
    elif pca_region == "SWIR":
        pca_columns = [
            col for col in chosen_columns
            if str(col).upper().startswith("SWIR_")
        ]
    else:
        pca_columns = chosen_columns.copy()

    pca_data = df[pca_columns].apply(
        pd.to_numeric,
        errors="coerce"
    ) if pca_columns else pd.DataFrame()

    if not pca_data.empty:
        pca_data = pca_data.dropna(axis=1, how="all")
        pca_data = pca_data.loc[
            :, pca_data.nunique(dropna=True) > 1
        ]

    if len(pca_data) >= 3 and len(pca_data.columns) >= 2:

        pca_data = pca_data.dropna(axis=0, how="all")
        pca_data = pca_data.fillna(pca_data.median())

        pca_data = pca_data.dropna(axis=1, how="all")

        if len(pca_data) >= 3 and len(pca_data.columns) >= 2:

            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(pca_data)

            component_count = min(
                3,
                scaled_data.shape[0],
                scaled_data.shape[1]
            )

            pca_model = PCA(n_components=component_count)
            pca_results = pca_model.fit_transform(scaled_data)

            explained_variance = (
                pca_model.explained_variance_ratio_ * 100
            )

            st.markdown("### Explained Variance")

            variance_df = pd.DataFrame({
                "Principal Component": [
                    f"PC{i + 1}" for i in range(component_count)
                ],
                "Explained Variance (%)": explained_variance.round(2)
            })

            st.dataframe(variance_df, width="stretch")

            cumulative_variance = explained_variance.cumsum()

            st.metric(
                "Total Variance Explained",
                f"{cumulative_variance[-1]:.2f}%"
            )

            pca_output = pd.DataFrame(
                pca_results,
                columns=[
                    f"PC{i + 1}" for i in range(component_count)
                ]
            )

            pca_output.insert(
                0,
                "Original Row Index",
                pca_data.index
            )

            for label_column in ["Sample_ID", "Crop", "Treatment"]:
                if label_column in df.columns:
                    pca_output[label_column] = (
                        df.loc[pca_data.index, label_column].values
                    )

            st.markdown("### 2D PCA Visualization")

            fig_pca = go.Figure()

            if "Crop" in pca_output.columns:
                for crop_name in pca_output["Crop"].dropna().unique():
                    crop_data = pca_output[
                        pca_output["Crop"] == crop_name
                    ]

                    fig_pca.add_trace(
                        go.Scatter(
                            x=crop_data["PC1"],
                            y=crop_data["PC2"],
                            mode="markers",
                            name=str(crop_name),
                            text=crop_data.get(
                                "Sample_ID",
                                crop_data["Original Row Index"]
                            ),
                            hovertemplate=(
                                "Sample: %{text}<br>"
                                "PC1: %{x:.3f}<br>"
                                "PC2: %{y:.3f}<extra></extra>"
                            )
                        )
                    )
            else:
                fig_pca.add_trace(
                    go.Scatter(
                        x=pca_output["PC1"],
                        y=pca_output["PC2"],
                        mode="markers",
                        text=pca_output["Original Row Index"],
                        name="Samples"
                    )
                )

            fig_pca.update_layout(
                title="PCA: First Two Principal Components",
                xaxis_title=f"PC1 ({explained_variance[0]:.2f}% variance)",
                yaxis_title=f"PC2 ({explained_variance[1]:.2f}% variance)",
                template="plotly_white",
                height=550
            )

            st.plotly_chart(fig_pca, width="stretch")

            if component_count >= 3:
                st.markdown("### 3D PCA Visualization")

                fig_pca_3d = go.Figure()

                fig_pca_3d.add_trace(
                    go.Scatter3d(
                        x=pca_output["PC1"],
                        y=pca_output["PC2"],
                        z=pca_output["PC3"],
                        mode="markers",
                        marker=dict(size=6),
                        text=pca_output["Original Row Index"],
                        name="Samples"
                    )
                )

                fig_pca_3d.update_layout(
                    title="3D PCA Spectral Visualization",
                    scene=dict(
                        xaxis_title="PC1",
                        yaxis_title="PC2",
                        zaxis_title="PC3"
                    ),
                    template="plotly_white",
                    height=650
                )

                st.plotly_chart(fig_pca_3d, width="stretch")

            st.markdown("### PCA Results")

            st.dataframe(pca_output.round(4), width="stretch")

            pca_csv = pca_output.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download PCA Results",
                data=pca_csv,
                file_name="spectral_pca_results.csv",
                mime="text/csv",
                key="download_pca_results"
            )

            st.info(
                "PCA identifies patterns and reduces data dimensions. "
                "It does not directly predict crop disease."
            )

        else:
            st.warning("Not enough valid samples or spectral columns for PCA.")

    else:
        st.info(
            "PCA requires at least 3 valid samples and 2 varying "
            "spectral wavelength columns."
        )
    # K-Means Spectral Clustering
    st.markdown("---")
    st.markdown("## Spectral Clustering (K-Means)")

    st.write(
        "Group crop samples according to similarities in their spectral signatures."
    )

    cluster_region = st.selectbox(
        "Select spectral region for clustering",
        ["All", "VNIR", "SWIR"],
        key="clustering_region"
    )

    cluster_columns = chosen_columns.copy()

    if cluster_region == "VNIR":
        cluster_columns = [
            col for col in cluster_columns
            if "VNIR" in col.upper()
        ]
    elif cluster_region == "SWIR":
        cluster_columns = [
            col for col in cluster_columns
            if "SWIR" in col.upper()
        ]

    if len(cluster_columns) < 2:
        st.warning("At least two spectral columns are required.")
    else:
        cluster_data = df[cluster_columns].apply(
            pd.to_numeric, errors="coerce"
        )

        cluster_data = cluster_data.dropna(axis=1, how="all")
        cluster_data = cluster_data.loc[
            :, cluster_data.nunique(dropna=True) > 1
        ]

        valid_rows = cluster_data.notna().any(axis=1)
        cluster_data = cluster_data.loc[valid_rows].copy()

        if cluster_data.shape[0] < 3 or cluster_data.shape[1] < 2:
            st.warning(
                "Clustering requires at least 3 valid samples "
                "and 2 non-constant spectral columns."
            )
        else:
            cluster_data = cluster_data.fillna(
                cluster_data.median()
            )

            max_clusters = min(10, cluster_data.shape[0] - 1)

            cluster_count = st.slider(
                "Number of clusters",
                min_value=2,
                max_value=max_clusters,
                value=min(3, max_clusters),
                key="kmeans_cluster_count"
            )

            if st.button(
                "Run Spectral Clustering",
                key="run_spectral_clustering"
            ):
                scaler = StandardScaler()
                scaled_data = scaler.fit_transform(cluster_data)

                kmeans = KMeans(
                    n_clusters=cluster_count,
                    random_state=42,
                    n_init=10
                )

                cluster_labels = kmeans.fit_predict(scaled_data)

                cluster_output = pd.DataFrame({
                    "Original_Row_Index": cluster_data.index,
                    "Cluster": cluster_labels
                })

                for label_column in ["Sample_ID", "Crop", "Treatment"]:
                    if label_column in df.columns:
                        cluster_output[label_column] = (
                            df.loc[cluster_data.index, label_column].values
                        )

                st.success("Spectral clustering completed!")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric("Total Samples", len(cluster_output))

                with col2:
                    st.metric("Number of Clusters", cluster_count)

                st.markdown("### Cluster Distribution")

                distribution = (
                    cluster_output["Cluster"]
                    .value_counts()
                    .sort_index()
                    .reset_index()
                )

                distribution.columns = ["Cluster", "Sample Count"]

                st.dataframe(
                    distribution,
                    width="stretch",
                    hide_index=True
                )

                fig_cluster = go.Figure()

                for cluster_id in sorted(cluster_output["Cluster"].unique()):
                    cluster_mask = cluster_labels == cluster_id

                    fig_cluster.add_trace(
                        go.Scatter(
                            x=scaled_data[cluster_mask, 0],
                            y=scaled_data[cluster_mask, 1],
                            mode="markers",
                            name=f"Cluster {cluster_id}",
                            text=cluster_output.loc[
                                cluster_mask, "Sample_ID"
                            ] if "Sample_ID" in cluster_output.columns
                            else None,
                            marker=dict(size=10)
                        )
                    )

                fig_cluster.update_layout(
                    title="K-Means Spectral Clusters",
                    xaxis_title="Standardized Spectral Feature 1",
                    yaxis_title="Standardized Spectral Feature 2",
                    template="plotly_white"
                )

                st.plotly_chart(
                    fig_cluster,
                    width="stretch"
                )

                st.markdown("### PCA-Based Cluster Visualization")

                pca_cluster = PCA(n_components=2)
                pca_coordinates = pca_cluster.fit_transform(scaled_data)

                fig_pca_cluster = go.Figure()

                for cluster_id in sorted(
                    cluster_output["Cluster"].unique()
                ):
                    cluster_mask = cluster_labels == cluster_id

                    fig_pca_cluster.add_trace(
                        go.Scatter(
                            x=pca_coordinates[cluster_mask, 0],
                            y=pca_coordinates[cluster_mask, 1],
                            mode="markers",
                            name=f"Cluster {cluster_id}",
                            marker=dict(size=10)
                        )
                    )

                fig_pca_cluster.update_layout(
                    title="PCA Visualization of Spectral Clusters",
                    xaxis_title="Principal Component 1",
                    yaxis_title="Principal Component 2",
                    template="plotly_white"
                )

                st.plotly_chart(
                    fig_pca_cluster,
                    width="stretch"
                )

                st.markdown("### Clustering Results")

                st.dataframe(
                    cluster_output,
                    width="stretch",
                    hide_index=True
                )

                csv_data = cluster_output.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Clustering Results CSV",
                    data=csv_data,
                    file_name="spectral_clustering_results.csv",
                    mime="text/csv",
                    key="download_clustering_results"
                )

                st.caption(
                    "Note: Clusters represent spectral similarity, "
                    "not confirmed crop disease classifications."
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










