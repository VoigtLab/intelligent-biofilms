import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import math
import argparse

def process_and_quantify_plate(image_path):
    """
    Processes a single multi-well plate image to isolate colonies and measure their area.

    Returns:
        img (ndarray): Original grayscale image.
        median_filtered (ndarray): Image after non-linear artifact removal.
        final_mask (ndarray): Binary mask strictly containing 0 (background) and 1 (colony).
        blob_data (list of tuples): Contains (Centroid_X, Centroid_Y, Area) for each valid colony.
    """
    # 1. Load the image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Warning: Could not read {image_path}. Skipping.")
        return None, None, None, None

    # 2. Non-linear Artifact Removal
    # Apply a 21x21 median filter to erase vertical artifacts while preserving sharp edges
    median_filtered = cv2.medianBlur(img, 3)

    # 3. Thresholding
    # Use Otsu's method to automatically find the optimal separation between colonies and background
    _, thresh = cv2.threshold(median_filtered, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 4. Contour Extraction
    # Find all boundaries in the thresholded image
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Initialize the binary mask with strict zeros
    final_mask = np.zeros_like(img)
    blob_data = []

    # 5. Filter, Mask, and Quantify
    for contour in contours:
        area = cv2.contourArea(contour)

        # Filter out microscopic noise (threshold set to > 500 pixels)
        if area > 5:
            # Draw the valid colony onto the mask with a strict value of 1
            cv2.drawContours(final_mask, [contour], -1, color=1, thickness=cv2.FILLED)

            # Calculate the spatial moments to find the center (centroid) of the colony
            # This ensures the area text is printed exactly in the middle of each blob
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
            else:
                cX, cY = 0, 0

            # Store the coordinates and the calculated area
            blob_data.append((cX, cY, area))

    return img, median_filtered, final_mask, blob_data

def batch_process_folder(input_folder, output_folder):
    """
    Iterates through all images in a folder, generates individual before/after plots,
    and complies a final 8x8 multi-image grid of the resulting masks.
    """
    # Ensure the output directory exists
    os.makedirs(output_folder, exist_ok=True)

    # Find all TIFF and PNG images in the input directory
    image_files = glob.glob(os.path.join(input_folder, '*.[tT][iI][fF]*'))
    image_files.extend(glob.glob(os.path.join(input_folder, '*.[pP][nN][gG]')))
    image_files.extend(glob.glob(os.path.join(input_folder, '*.[Jj][pP][gG]')))

    # Sort files alphabetically for consistent processing order
    image_files = sorted(image_files)

    if not image_files:
        print("No images found in the specified folder.")
        return

    print(f"Found {len(image_files)} images. Beginning batch processing...")

    # Data structure to hold results for the final 8x8 grid
    # We cap this at 64 images since an 8x8 grid can only hold 64 plots
    grid_data = []

    for idx, img_path in enumerate(image_files):
        filename = os.path.basename(img_path)
        print(f"Processing [{idx+1}/{len(image_files)}]: {filename}")

        # Run the quantification algorithm
        img, median, mask, blobs = process_and_quantify_plate(img_path)
        if img is None:
            continue

        if len(grid_data) < 64:
            grid_data.append({'filename': filename, 'mask': mask, 'blobs': blobs})

        # --- Generate Individual "Before and After" Plot ---
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # Plot 1: Original Image
        axes[0].imshow(img, cmap='gray')
        axes[0].set_title('Original Plate')
        axes[0].axis('off')

        # Plot 2: Median Filter Step
        axes[1].imshow(median, cmap='gray')
        axes[1].set_title('Median Filtered Artifacts')
        axes[1].axis('off')

        # Plot 3: Final Mask with Quantified Area Annotations
        # Multiply by 255 solely for visualization so it shows as white, actual array is 0s and 1s
        axes[2].imshow(mask * 255, cmap='gray')
        axes[2].set_title(f'Final Mask (N={len(blobs)} Colonies)')
        axes[2].axis('off')

        # Iterate through the calculated blobs and print the area in red, 8pt font
        for (cX, cY, area) in blobs:
            # Note: ha='center' aligns the text horizontally over the centroid coordinates
            axes[2].text(cX, cY, str(int(area)), color='red', fontsize=8, ha='center', va='center')

        plt.tight_layout()
        output_filepath = os.path.join(output_folder, f"processed_{filename}.png")
        plt.savefig(output_filepath, dpi=150)
        plt.close(fig) # Free memory

    # --- Generate the 8x8 Summary Grid ---
    print("Generating 8x8 summary grid...")
    fig_grid, axes_grid = plt.subplots(8, 8, figsize=(30, 30))
    axes_grid = axes_grid.flatten() # Flatten the 8x8 matrix into a 1D array for easier iteration

    for i in range(64):
        ax = axes_grid[i]

        # If we have data for this grid slot, plot it
        if i < len(grid_data):
            data = grid_data[i]
            ax.imshow(data['mask'] * 255, cmap='gray')
            ax.set_title(data['filename'][:15] + "...", fontsize=10) # Truncate long filenames

            # Print the quantified area for every blob in this specific mask
            for (cX, cY, area) in data['blobs']:
                ax.text(cX, cY, str(int(area)), color='red', fontsize=8, ha='center', va='center')

        # Turn off axes for all subplots (both used and empty) to keep the grid clean
        ax.axis('off')

    plt.tight_layout()
    summary_path = os.path.join(output_folder, "summary_grid_8x8.png")
    plt.savefig(summary_path, dpi=200)
    plt.close(fig_grid)

    print(f"Batch processing complete. Results saved to: {output_folder}")

# ==========================================
# Execution Block
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Batch process multi-well plate images: isolate colonies, quantify their "
                     "area, and generate before/after plots plus an 8x8 summary grid."
    )
    parser.add_argument(
        "-i", "--input",
        required=True,
        help="Path to the input folder containing plate images (TIFF/PNG/JPG)."
    )
    parser.add_argument(
        "-o", "--output",
        required=True,
        help="Path to the output folder where results will be saved (created if it doesn't exist)."
    )
    args = parser.parse_args()

    if not os.path.isdir(args.input):
        parser.error(f"Input directory does not exist: {args.input}")

    batch_process_folder(args.input, args.output)
