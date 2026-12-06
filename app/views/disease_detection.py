import streamlit as st
import pandas as pd

from app.components.header import render_header, render_hero


def load_csv(uploaded_file):
    uploaded_file.seek(0)

    try:
        return pd.read_csv(
            uploaded_file,
            sep=None,
            engine="python",
            encoding="utf-8"
        )
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        return pd.read_csv(
            uploaded_file,
            sep=None,
            engine="python",
            encoding="cp1252"
        )


def render():

    render_header(
        "Crop Disease Detection",
        "Upload and analyse your hyperspectral crop dataset."
    )

    render_hero(
        "DATASET ANALYSIS",
        "Analyse Your Crop Samples",
        "Upload a CSV dataset to explore its structure and spectral information."
    )

    uploaded = st.file_uploader(
        "Upload hyperspectral CSV dataset",
        type=["csv"],
        key="hyperspectral_csv"
    )

    if uploaded is None:
        st.info("Upload a CSV dataset to begin the analysis.")

        if "hyperspectral_df" in st.session_state:
            st.caption(
                "A previously uploaded dataset is available in this session."
            )
        return

    try:
        df = load_csv(uploaded)

        if df.empty:
            st.warning("The uploaded CSV contains no records.")
            return

        if len(df.columns) == 0:
            st.error("The uploaded CSV does not contain any columns.")
            return

        if df.dropna(how="all").empty:
            st.warning("The uploaded CSV contains only empty records.")
            return

        # Store dataset for other dashboard modules
        st.session_state["hyperspectral_df"] = df
        st.session_state["hyperspectral_filename"] = uploaded.name

        st.success(f"Dataset successfully loaded: {uploaded.name}")

        # Dataset overview
        total_records = len(df)
        total_columns = len(df.columns)
        total_missing = int(df.isna().sum().sum())
        duplicate_records = int(df.duplicated().sum())
        total_cells = total_records * total_columns

        missing_percentage = (
            total_missing / total_cells * 100
            if total_cells else 0
        )

        quality_score = max(0, 100 - missing_percentage)

        st.markdown("## Dataset Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Records", f"{total_records:,}")
        col2.metric("Total Columns", f"{total_columns:,}")
        col3.metric("Missing Values", f"{total_missing:,}")
        col4.metric("Duplicate Records", f"{duplicate_records:,}")

        col5, col6 = st.columns(2)

        col5.metric(
            "Data Completeness",
            f"{quality_score:.2f}%"
        )

        col6.metric(
            "Missing Data",
            f"{missing_percentage:.2f}%"
        )

        st.progress(float(quality_score / 100))

        st.caption(
            "Data completeness is calculated using the percentage "
            "of non-missing cells. It does not measure prediction accuracy."
        )

        # Dataset preview
        st.markdown("---")
        st.markdown("## Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        # Missing value analysis
        st.markdown("---")
        st.markdown("## Missing Value Analysis")

        missing = df.isna().sum()

        missing_df = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": missing.values,
            "Missing Percentage": (
                missing.values / total_records * 100
            ).round(2)
        })

        missing_df = missing_df[
            missing_df["Missing Values"] > 0
        ].sort_values(
            by="Missing Percentage",
            ascending=False
        )

        if missing_df.empty:
            st.success("No missing values detected.")
        else:
            st.warning(
                f"Missing values detected in {len(missing_df)} columns."
            )

            st.dataframe(
                missing_df,
                use_container_width=True
            )

        # Duplicate record analysis
        st.markdown("---")
        st.markdown("## Duplicate Record Analysis")

        if duplicate_records == 0:
            st.success("No duplicate records detected.")
        else:
            st.warning(
                f"{duplicate_records} duplicate records detected."
            )

            if st.checkbox("Show duplicate records"):
                st.dataframe(
                    df[df.duplicated(keep=False)],
                    use_container_width=True
                )

        # Column information
        st.markdown("---")
        st.markdown("## Column Information")

        column_info = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Non-Missing Values": df.notna().sum().values,
            "Unique Values": df.nunique().values
        })

        st.dataframe(
            column_info,
            use_container_width=True
        )

        # Spectral identification
        st.markdown("---")
        st.markdown("## Spectral Data Identification")

        spectral_columns = [
            col for col in df.columns
            if str(col).upper().startswith(("VNIR_", "SWIR_"))
        ]

        vnir_columns = [
            col for col in spectral_columns
            if str(col).upper().startswith("VNIR_")
        ]

        swir_columns = [
            col for col in spectral_columns
            if str(col).upper().startswith("SWIR_")
        ]

        spec1, spec2, spec3 = st.columns(3)

        spec1.metric("Total Spectral Features", len(spectral_columns))
        spec2.metric("VNIR Features", len(vnir_columns))
        spec3.metric("SWIR Features", len(swir_columns))

        if spectral_columns:
            st.success(
                f"Detected {len(spectral_columns)} spectral columns."
            )

            with st.expander("View detected spectral columns"):
                st.write(spectral_columns)
        else:
            st.info(
                "No VNIR_ or SWIR_ prefixed columns detected."
            )

        # Numerical statistics
        st.markdown("---")
        st.markdown("## Numerical Statistics")

        numeric_df = df.select_dtypes(include="number")

        if not numeric_df.empty:
            st.dataframe(
                numeric_df.describe().round(3),
                use_container_width=True
            )
        else:
            st.info("No numerical columns available.")

        # Downloadable quality report
        st.markdown("---")
        st.markdown("## Download Dataset Quality Report")

        report = column_info.merge(
            missing_df[["Column", "Missing Percentage"]].rename(
                columns={"Column": "Column Name"}
            ),
            on="Column Name",
            how="left"
        )

        report["Missing Percentage"] = (
            report["Missing Percentage"].fillna(0)
        )

        csv_report = report.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Data Quality Report",
            data=csv_report,
            file_name="terraspectra_data_quality_report.csv",
            mime="text/csv"
        )

        st.success(
            "Dataset inspection and quality analysis completed successfully."
        )

        st.caption(
            "This module performs dataset inspection and spectral feature "
            "identification. It does not generate ML disease predictions."
        )

    except pd.errors.EmptyDataError:
        st.error("The uploaded file is empty or contains no readable CSV data.")

    except pd.errors.ParserError:
        st.error("Unable to parse the CSV. Please check its format.")

    except Exception as error:
        st.error(f"Unable to process CSV: {error}")
