from PIL import Image
import os

# ==========================================
# CONFIGURATION
# ==========================================

IMAGE_PATH = r"C:\Users\MASTER\Downloads\WhatsApp Image 2026-12-02 at 10.40.49 PM.jpeg"

PDF_PATH = r"C:\Users\MASTER\Downloads\Resumes\TEST\AI_ML_STRONG_ADITYA_GOYAL.pdf"


# ==========================================
# IMAGE TO PDF CONVERSION
# ==========================================


def image_to_pdf(image_path, pdf_path):

    try:
        # Check whether image exists
        if not os.path.exists(image_path):
            print("Error: Image file not found!")
            return

        # Open image
        image = Image.open(image_path)

        # Convert image to RGB (required for PDF)
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Save image as PDF
        image.save(pdf_path, "PDF", resolution=100.0)

        print("Image successfully converted to PDF!")
        print(f"Saved at: {pdf_path}")

    except Exception as e:
        print(f"Error: {e}")


# ==========================================
# EXECUTION
# ==========================================

image_to_pdf(IMAGE_PATH, PDF_PATH)
