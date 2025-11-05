import fitz  # PyMuPDF
import io
from PIL import Image
import hashlib
import os

def get_image_hash(image_bytes):
    """Calculate hash of image bytes to identify duplicates"""
    return hashlib.md5(image_bytes).hexdigest()

# file path you want to extract images from
file = "test.pdf"

# open the file
pdf_file = fitz.open(file)

# Dictionary to store image hashes
seen_images = {}

# iterate over PDF pages
for page_index in range(len(pdf_file)):
    # get the page itself
    page = pdf_file.load_page(page_index)
    image_list = page.get_images(full=True)

    # printing number of images found in this page
    if image_list:
        print(f"[+] Found a total of {len(image_list)} images on page {page_index}")
    else:
        print("[!] No images found on page", page_index)

    for image_index, img in enumerate(image_list, start=1):
        # get the XREF of the image
        xref = img[0]

        # extract the image bytes
        base_image = pdf_file.extract_image(xref)
        image_bytes = base_image["image"]

        # Calculate image hash
        image_hash = get_image_hash(image_bytes)

        base_dir = "extracted_images"

        # Only save if we haven't seen this image before
        if image_hash not in seen_images:
            # get the image extension
            image_ext = base_image["ext"]

            # save the image
            image_name = f"{file.filename}image{page_index+1}_{image_index}.{image_ext}"
            with open(f"{base_dir}/{image_name}", "wb") as image_file:
                image_file.write(image_bytes)
                print(f"[+] Image saved as {image_name}")

            # Store the filename with this hash
            seen_images[image_hash] = image_name
        else:
            print(f"[!] Duplicate image found on page {page_index} (same as {seen_images[image_hash]})")

pdf_file.close()

# Print summary
print(f"\nSummary:")
print(f"Total unique images saved: {len(seen_images)}")