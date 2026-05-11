from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import uuid
import re
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from rag_pipeline import RAGPipeline
import pandas as pd

load_dotenv()

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'pdf', 'csv'}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Global variables
pipeline = None
pdf_files = []
csv_files = []

# Section mapping
SECTION_MAPPING = {
    "Gas": "gas",
    "Product Info": "product",
    "Policies": "policies",
    "Supply": "supply",
    "Marketing": "marketing",
    "Demand & Economic Study": "demand",
    "AI Knowledge Hub": "ai"
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ============================================================
# TEST ENDPOINT
# ============================================================
@app.route('/api/test', methods=['GET', 'OPTIONS'])
def test():
    if request.method == 'OPTIONS':
        return '', 200
    return jsonify({'message': 'API is working!', 'csv_support': True})

# ============================================================
# STATUS ENDPOINT
# ============================================================
@app.route('/api/status', methods=['GET', 'OPTIONS'])
def get_status():
    if request.method == 'OPTIONS':
        return '', 200
    return jsonify({
        'pipeline_ready': pipeline is not None,
        'pdf_count': len(pdf_files),
        'csv_count': len(csv_files),
        'pdfs': [os.path.basename(f) for f in pdf_files],
        'csvs': [os.path.basename(f) for f in csv_files]
    })

# ============================================================
# UPLOAD ENDPOINT
# ============================================================
@app.route('/api/upload', methods=['POST', 'OPTIONS'])
def upload_files():
    global pdf_files, csv_files, pipeline
    
    if request.method == 'OPTIONS':
        return '', 200
    
    pipeline = None
    pdf_files = []
    csv_files = []
    
    if 'files' not in request.files:
        return jsonify({'error': 'No files uploaded'}), 400
    
    files = request.files.getlist('files')
    uploaded_paths = []
    new_pdfs = 0
    new_csvs = 0
    
    for file in files:
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            unique_filename = f"{uuid.uuid4().hex}_{filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            file.save(filepath)
            uploaded_paths.append(filepath)
            
            if filename.lower().endswith('.pdf'):
                pdf_files.append(filepath)
                new_pdfs += 1
                print(f"📄 Uploaded PDF: {filename}")
            elif filename.lower().endswith('.csv'):
                csv_files.append(filepath)
                new_csvs += 1
                try:
                    df = pd.read_csv(filepath)
                    print(f"📊 Uploaded CSV: {filename} ({df.shape[0]} rows x {df.shape[1]} cols)")
                except Exception as e:
                    print(f"   ⚠️ Could not preview CSV: {e}")
    
    return jsonify({
        'success': True,
        'message': f'Uploaded {len(uploaded_paths)} file(s) ({new_pdfs} PDF, {new_csvs} CSV)',
        'files': [os.path.basename(f) for f in uploaded_paths],
        'pdf_count': len(pdf_files),
        'csv_count': len(csv_files)
    })

# ============================================================
# BUILD ENDPOINT
# ============================================================
@app.route('/api/build', methods=['POST', 'OPTIONS'])
def build_pipeline():
    global pipeline
    
    if request.method == 'OPTIONS':
        return '', 200
    
    if not pdf_files and not csv_files:
        return jsonify({'error': 'No files uploaded. Please upload PDF or CSV files first.'}), 400
    
    try:
        print("=" * 50)
        print("🔨 Building Knowledge Base")
        print("=" * 50)
        print(f"📄 PDFs: {len(pdf_files)}")
        print(f"📊 CSVs: {len(csv_files)}")
        
        pipeline = RAGPipeline()
        
        if pdf_files:
            print("\n📄 Processing PDFs...")
            pipeline.build(pdf_paths=pdf_files, use_faq_optimized=True)
        
        if csv_files:
            print("\n📊 Processing CSV files...")
            for csv_path in csv_files:
                try:
                    add_csv_to_pipeline(pipeline, csv_path)
                except Exception as e:
                    print(f"   ❌ Error processing {csv_path}: {e}")
        
        print("\n✅ Pipeline built successfully!")
        return jsonify({'success': True, 'message': f'Knowledge base built with {len(pdf_files)} PDF(s) and {len(csv_files)} CSV(s)!'})
    except Exception as e:
        print(f"❌ Build error: {str(e)}")
        return jsonify({'error': str(e)}), 500

# ============================================================
# HELPER FUNCTION FOR CSV - NO SUMMARIZATION (Saves credits!)
# ============================================================
def add_csv_to_pipeline(pipeline, csv_path):
    """Add CSV data to the existing pipeline's knowledge base without summarization"""
    filename = os.path.basename(csv_path)
    print(f"   📊 Processing: {filename}")
    
    df = pd.read_csv(csv_path)
    texts = []
    
    # Convert each row to a descriptive text
    for idx, row in df.iterrows():
        row_parts = []
        for col, val in row.items():
            if pd.notna(val):
                row_parts.append(f"{col}: {val}")
        
        text = f"Data from {filename} - Row {idx + 1}: " + ", ".join(row_parts)
        texts.append(text)
    
    print(f"      📝 Created {len(texts)} text entries from CSV")
    
    # Add raw text without summarization (saves API credits!)
    if hasattr(pipeline, 'add_to_retriever'):
        pipeline.add_to_retriever(texts, texts, source=filename)
        print(f"      ✅ Added {len(texts)} documents to retriever")
    else:
        print("      ⚠️ add_to_retriever method not found")

# ============================================================
# CHAT ENDPOINT - RETURNS ACTUAL ANSWER
# ============================================================
@app.route('/api/chat', methods=['POST', 'OPTIONS'])
def chat():
    global pipeline
    
    if request.method == 'OPTIONS':
        return '', 200
    
    if not pipeline:
        return jsonify({'error': 'Knowledge base not built. Please build first.'}), 400
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'Invalid JSON'}), 400
        
        question = data.get('question', '')
        section = data.get('section', '')
        
        if not question:
            return jsonify({'error': 'No question provided'}), 400
        
        section_context = SECTION_MAPPING.get(section, section)
        enhanced_question = f"[Section: {section_context}] {question}"
        
        print(f"💬 Question: {enhanced_question[:100]}...")
        
        # Get answer from pipeline
        answer = pipeline.ask(enhanced_question)
        
        print(f"📝 Answer length: {len(answer)} chars")
        
        # Return the actual answer
        return jsonify({
            'success': True,
            'answer': answer,
            'sources': 'Gas Production Data'
        })
    except Exception as e:
        print(f"❌ Chat error: {str(e)}")
        return jsonify({'error': str(e)}), 500

# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    print("=" * 50)
    print("🚀 PPAC API Server Starting...")
    print("=" * 50)
    print(f"📍 Server: http://127.0.0.1:8000")
    print(f"📍 Test: http://127.0.0.1:8000/api/test")
    print(f"📍 Status: http://127.0.0.1:8000/api/status")
    print(f"📍 Upload PDF and CSV files")
    print("=" * 50)
    app.run(debug=True, host='127.0.0.1', port=8000)