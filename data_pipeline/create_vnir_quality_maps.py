from pathlib import Path

import numpy as np
import spectral
import matplotlib.pyplot as plt
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATH CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

HDR_PATH = ROOT / "data" / "raw" / "VNIR" / "13_G.hdr"

OUTPUT_FOLDER = (
    ROOT / "data" / "processed" / "vnir_quality_maps"
)

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. VNIR SPATIAL QUALITY ANALYSIS
# --------------------------------------------------

def create_quality_maps():

    print("\nTERRASPECTRA: VNIR SPATIAL QUALITY ANALYSIS")
    print("=" * 60)

    # Check input file
    if not HDR_PATH.exists():
        raise FileNotFoundError(
            f"VNIR header file not found: {HDR_PATH}"
        )

    # Load hyperspectral image
    print("\nLoading hyperspectral image...")

    image = spectral.open_image(str(HDR_PATH))

    cube = np.asarray(image.load(), dtype=np.float32)

    height, width, bands = cube.shape

    print("\nIMAGE INFORMATION")
    print("-" * 40)

    print("Image height:", height)
    print("Image width:", width)
    print("Number of spectral bands:", bands)

    # Read ignore value from metadata
    ignore_value = image.metadata.get(
        "data ignore value", 4095
    )

    ignore_value = float(ignore_value)

    print("Ignore value:", ignore_value)


    # --------------------------------------------------
    # 3. IDENTIFY INVALID MEASUREMENTS
    # --------------------------------------------------

    finite_mask = np.isfinite(cube)

    ignore_mask = cube == ignore_value

    zero_mask = cube == 0

    # Count invalid measurements per spatial pixel

    ignore_count = np.sum(ignore_mask, axis=2)

    zero_count = np.sum(zero_mask, axis=2)

    nonfinite_count = np.sum(~finite_mask, axis=2)

    # Valid measurements exclude:
    # Ignore values, zero values, NaN and infinity

    valid_mask = (
        finite_mask
        & ~ignore_mask
        & ~zero_mask
    )

    valid_count = np.sum(valid_mask, axis=2)

    invalid_count = bands - valid_count

    # Calculate valid spectral fraction

    valid_fraction = valid_count / bands

    invalid_fraction = invalid_count / bands


    # --------------------------------------------------
    # 4. GENERATE SPATIAL QUALITY MASKS
    # --------------------------------------------------

    invalid_pixel_map = invalid_count > 0

    zero_pixel_map = zero_count > 0

    ignore_pixel_map = ignore_count > 0

    nonfinite_pixel_map = nonfinite_count > 0

    fully_valid_pixel_map = valid_count == bands


    # --------------------------------------------------
    # 5. QUALITY STATISTICS
    # --------------------------------------------------

    total_pixels = height * width

    print("\nSPATIAL QUALITY SUMMARY")
    print("-" * 40)

    print("Total spatial pixels:", total_pixels)

    print(
        "Pixels containing ignore values:",
        np.sum(ignore_pixel_map)
    )

    print(
        "Pixels containing zero values:",
        np.sum(zero_pixel_map)
    )

    print(
        "Pixels containing NaN/Inf values:",
        np.sum(nonfinite_pixel_map)
    )

    print(
        "Pixels containing invalid measurements:",
        np.sum(invalid_pixel_map)
    )

    print(
        "Pixels with all bands valid:",
        np.sum(fully_valid_pixel_map)
    )

    print(
        "Average valid spectral fraction:",
        round(np.mean(valid_fraction) * 100, 2),
        "%"
    )

    print(
        "Average invalid spectral fraction:",
        round(np.mean(invalid_fraction) * 100, 2),
        "%"
    )


    # --------------------------------------------------
    # 6. CREATE SPATIAL QUALITY MAPS
    # --------------------------------------------------

    fig, axes = plt.subplots(
        2, 3,
        figsize=(17, 10)
    )

    images = [

        (
            ignore_count,
            "Ignore Value Count"
        ),

        (
            zero_count,
            "Zero Value Count"
        ),

        (
            nonfinite_count,
            "NaN / Inf Count"
        ),

        (
            valid_fraction,
            "Valid Spectral Fraction"
        ),

        (
            invalid_fraction,
            "Invalid Spectral Fraction"
        ),

        (
            invalid_pixel_map,
            "Invalid Pixel Distribution"
        )

    ]

    for ax, (data, title) in zip(
        axes.flat, images
    ):

        plot = ax.imshow(
            data,
            cmap="viridis",
            interpolation="nearest"
        )

        ax.set_title(title, fontsize=11)

        ax.set_xlabel("Image Width (pixels)")

        ax.set_ylabel("Image Height (pixels)")

        fig.colorbar(
            plot,
            ax=ax,
            fraction=0.046
        )

    plt.suptitle(
        "TERRASPECTRA - VNIR SPATIAL QUALITY MAPS",
        fontsize=15,
        fontweight="bold"
    )

    plt.tight_layout()

    # Save spatial quality maps

    output_path = (
        OUTPUT_FOLDER /
        "vnir_spatial_quality_maps.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nQUALITY MAP SAVED:")
    print(output_path)


    # --------------------------------------------------
    # 7. SAVE QUALITY STATISTICS AS CSV
    # --------------------------------------------------

    summary = {

        "Metric": [
            "Total Pixels",
            "Pixels with Ignore Values",
            "Pixels with Zero Values",
            "Pixels with NaN/Inf Values",
            "Pixels with Invalid Measurements",
            "Pixels with All Bands Valid",
            "Average Valid Fraction (%)",
            "Average Invalid Fraction (%)"
        ],

        "Value": [

            total_pixels,

            int(np.sum(ignore_pixel_map)),

            int(np.sum(zero_pixel_map)),

            int(np.sum(nonfinite_pixel_map)),

            int(np.sum(invalid_pixel_map)),

            int(np.sum(fully_valid_pixel_map)),

            round(np.mean(valid_fraction) * 100, 2),

            round(np.mean(invalid_fraction) * 100, 2)

        ]

    }

    df = pd.DataFrame(summary)

    csv_path = (
        OUTPUT_FOLDER /
        "vnir_quality_summary.csv"
    )

    df.to_csv(
        csv_path,
        index=False
    )

    print("\nQUALITY REPORT SAVED:")
    print(csv_path)


    # --------------------------------------------------
    # 8. COMPLETION
    # --------------------------------------------------

    print("\n" + "=" * 60)

    print("VNIR SPATIAL QUALITY ANALYSIS COMPLETED!")

    print("=" * 60)


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    create_quality_maps()
