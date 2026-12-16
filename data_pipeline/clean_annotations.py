from pathlib import Path
import pandas as pd

# =====================================================
# TERRASPECTRA - DATA CLEANING
# =====================================================

# Project root directory
ROOT = Path(__file__).resolve().parents[1]

# Input directory
RAW_FOLDER = ROOT / "data" / "raw"

# Output directory
OUTPUT_FOLDER = ROOT / "data" / "processed"

# Create output directory
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


def clean_datasets():

    print("\n========== TERRASPECTRA DATA CLEANING ==========\n")

    # -------------------------------------------------
    # 1. Define input file paths
    # -------------------------------------------------

    vnir_path = RAW_FOLDER / "VNIR_data.csv"
    swir_path = RAW_FOLDER / "SWIR_data.csv"
    description_path = RAW_FOLDER / "Data_description.csv"

    # -------------------------------------------------
    # 2. Check input files
    # -------------------------------------------------

    input_files = [
        vnir_path,
        swir_path,
        description_path
    ]

    for file in input_files:

        if not file.exists():
            raise FileNotFoundError(
                f"Input file not found: {file}"
            )

    print("All input files found successfully.")

    # -------------------------------------------------
    # 3. Load VNIR dataset
    # -------------------------------------------------

    vnir = pd.read_csv(
        vnir_path,
        sep=";",
        skiprows=3,
        encoding="cp1252"
    )

    # -------------------------------------------------
    # 4. Load SWIR dataset
    # -------------------------------------------------

    swir = pd.read_csv(
        swir_path,
        sep=";",
        skiprows=3,
        encoding="cp1252"
    )

    # -------------------------------------------------
    # 5. Load disease description dataset
    # -------------------------------------------------

    description = pd.read_csv(
        description_path,
        sep=";",
        skiprows=2,
        encoding="cp1252"
    )

    print("\nOriginal Dataset Dimensions:")

    print("VNIR:", vnir.shape)
    print("SWIR:", swir.shape)
    print("Description:", description.shape)

    # -------------------------------------------------
    # 6. Clean column names
    # -------------------------------------------------

    for df in [vnir, swir, description]:

        df.columns = df.columns.str.strip()

        # Convert empty strings into missing values
        df.replace(r"^\s*$", pd.NA, regex=True, inplace=True)

    # -------------------------------------------------
    # 7. Clean VNIR dataset
    # -------------------------------------------------

    if "Pot [2]" not in vnir.columns:
        raise ValueError("Pot [2] column missing in VNIR dataset.")

    vnir_before = len(vnir)

    vnir = vnir.dropna(
        subset=["Pot [2]"]
    ).copy()

    vnir = vnir.dropna(how="all")

    vnir_removed = vnir_before - len(vnir)

    # -------------------------------------------------
    # 8. Clean SWIR dataset
    # -------------------------------------------------

    if "Pot [2]" not in swir.columns:
        raise ValueError("Pot [2] column missing in SWIR dataset.")

    swir_before = len(swir)

    swir = swir.dropna(
        subset=["Pot [2]"]
    ).copy()

    swir = swir.dropna(how="all")

    swir_removed = swir_before - len(swir)

    # -------------------------------------------------
    # 9. Clean description dataset
    # -------------------------------------------------

    description = description.iloc[:, :6].copy()

    required_columns = ["Pot [1]", "Treatment [5]"]

    for column in required_columns:

        if column not in description.columns:
            raise ValueError(
                f"Required column missing: {column}"
            )

    description_before = len(description)

    description = description.dropna(
        subset=required_columns
    ).copy()

    description = description.dropna(how="all")

    description_removed = (
        description_before - len(description)
    )

    # -------------------------------------------------
    # 10. Save cleaned datasets
    # -------------------------------------------------

    vnir_output = OUTPUT_FOLDER / "VNIR_cleaned.csv"
    swir_output = OUTPUT_FOLDER / "SWIR_cleaned.csv"

    description_output = (
        OUTPUT_FOLDER / "Data_description_cleaned.csv"
    )

    vnir.to_csv(
        vnir_output,
        index=False
    )

    swir.to_csv(
        swir_output,
        index=False
    )

    description.to_csv(
        description_output,
        index=False
    )

    # -------------------------------------------------
    # 11. Generate cleaning summary
    # -------------------------------------------------

    summary = pd.DataFrame({

        "Dataset": [
            "VNIR",
            "SWIR",
            "Description"
        ],

        "Original Rows": [
            vnir_before,
            swir_before,
            description_before
        ],

        "Removed Rows": [
            vnir_removed,
            swir_removed,
            description_removed
        ],

        "Final Rows": [
            len(vnir),
            len(swir),
            len(description)
        ],

        "Final Columns": [
            len(vnir.columns),
            len(swir.columns),
            len(description.columns)
        ]

    })

    summary.to_csv(
        OUTPUT_FOLDER / "cleaning_summary.csv",
        index=False
    )

    # -------------------------------------------------
    # 12. Display results
    # -------------------------------------------------

    print("\n========== CLEANING RESULTS ==========\n")

    print(summary.to_string(index=False))

    print("\nFinal Dataset Dimensions:")

    print("VNIR:", vnir.shape)
    print("SWIR:", swir.shape)
    print("Description:", description.shape)

    # -------------------------------------------------
    # 13. Disease distribution
    # -------------------------------------------------

    print("\n========== DISEASE DISTRIBUTION ==========\n")

    print(
        description["Treatment [5]"].value_counts()
    )

    # -------------------------------------------------
    # 14. Completion message
    # -------------------------------------------------

    print("\n========== CLEANING COMPLETED ==========")

    print("\nFiles saved successfully:")

    print(vnir_output)
    print(swir_output)
    print(description_output)

    print(
        OUTPUT_FOLDER / "cleaning_summary.csv"
    )

    print("\n========================================")


# =====================================================
# MAIN EXECUTION
# =====================================================

if __name__ == "__main__":

    clean_datasets()
