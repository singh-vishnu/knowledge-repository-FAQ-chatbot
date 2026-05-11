"""
PDF Extractor Module - Handles extraction of text, tables, and images from PDFs
Fixed for Windows Tesseract PATH issue
"""

import os
import sys

# ============================================
# FIX: Add Tesseract to PATH for Windows
# ============================================
tesseract_dir = r"C:\Program Files\Tesseract-OCR"

# Check if Tesseract exists at the common location
if os.path.exists(tesseract_dir):
    # Add Tesseract to system PATH for this process
    os.environ["PATH"] = tesseract_dir + os.pathsep + os.environ.get("PATH", "")
    print(f"✅ Added {tesseract_dir} to PATH")
    
    # Also configure pytesseract if available
    try:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = os.path.join(tesseract_dir, "tesseract.exe")
        print(f"✅ pytesseract configured: {pytesseract.pytesseract.tesseract_cmd}")
    except ImportError:
        print("⚠️ pytesseract not installed, OCR may be limited")
else:
    print(f"⚠️ Tesseract not found at {tesseract_dir}")
    print("   If your PDF has selectable text, it will still work.")
    print("   For scanned PDFs, install Tesseract from: https://github.com/UB-Mannheim/tesseract/wiki")
# ============================================

from unstructured.partition.pdf import partition_pdf

def extract_from_pdf(pdf_path, output_dir="extracted_faq_data"):
    """
    Extract text, tables, and images from PDF using Unstructured + Camelot
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"   📄 Processing: {pdf_path}")
    
    # Set padding for image extraction
    os.environ["EXTRACT_IMAGE_BLOCK_CROP_HORIZONTAL_PAD"] = "100"
    os.environ["EXTRACT_IMAGE_BLOCK_CROP_VERTICAL_PAD"] = "100"
    
    # Extract text and images with unstructured
    raw_pdf_elements = partition_pdf(
        filename=pdf_path,
        strategy="fast",  # Use fast for text/images
        extract_images_in_pdf=True,
        extract_image_block_types=["Image"],
        extract_image_block_to_payload=False,
        extract_image_block_output_dir=output_dir,
    )
    
    # Extract text elements
    texts = []
    for element in raw_pdf_elements:
        element_type = str(type(element))
        if "Text" in element_type or "NarrativeText" in element_type or "Title" in element_type:
            texts.append(str(element))
    
    # Extract tables with Camelot (much better for tables!)
    tables_text = []
    try:
        import camelot
        
        # Try lattice mode (for tables with borders)
        tables = camelot.read_pdf(pdf_path, pages='all', flavor='lattice')
        
        if len(tables) == 0:
            # Try stream mode (for borderless tables)
            tables = camelot.read_pdf(pdf_path, pages='all', flavor='stream')
        
        for i, table in enumerate(tables):
            df = table.df
            # Convert to clean markdown table
            table_md = df.to_markdown()
            tables_text.append(table_md)
            print(f"   📊 Camelot extracted Table {i+1}: {df.shape[0]} rows x {df.shape[1]} columns")
            
    except Exception as e:
        print(f"   ⚠️ Camelot failed: {e}")
    
    # Get images
    images = []
    for element in raw_pdf_elements:
        if "Image" in str(type(element)):
            images.append(str(element))
    
    print(f"✅ Extracted from {pdf_path}:")
    print(f"   - Text chunks: {len(texts)}")
    print(f"   - Tables (Camelot): {len(tables_text)}")
    print(f"   - Images: {len(images)}")
    
    # Show preview of first table
    if tables_text:
        print(f"\n   📊 First table preview (first 200 chars):")
        print(f"   {tables_text[0][:200]}...")
    
    return {
        "texts": texts,
        "tables": tables_text,  # Using Camelot tables!
        "images": images,
        "image_paths": [output_dir] if images else [],
        "output_dir": output_dir
    }
    

def extract_multiple_pdfs(pdf_paths):
    """Extract from multiple PDFs"""
    all_data = {
        "texts": [],
        "tables": [],
        "images": [],
        "image_paths": []
    }
    
    for i, pdf_path in enumerate(pdf_paths):
        output_dir = f"extracted_faq_{i}"
        data = extract_from_pdf(pdf_path, output_dir)
        
        all_data["texts"].extend(data["texts"])
        all_data["tables"].extend(data["tables"])
        all_data["image_paths"].extend(data["image_paths"])
    
    print(f"\n📊 Total extracted: {len(all_data['texts'])} text chunks, {len(all_data['tables'])} tables")
    return all_data

# Quick test function
if __name__ == "__main__":
    # Test if Tesseract is accessible
    try:
        import subprocess
        result = subprocess.run(['tesseract', '--version'], capture_output=True, text=True)
        if result.returncode == 0:
            version_line = result.stdout.split('\n')[0] if result.stdout else result.stderr.split('\n')[0]
            print(f"✅ Tesseract version: {version_line[:50]}")
        else:
            print("⚠️ Tesseract not in PATH, but text-based PDFs will still work")
    except FileNotFoundError:
        print("⚠️ Tesseract command not found, but text-based PDFs will still work")
    
    print("\n📌 Extractor module ready!")