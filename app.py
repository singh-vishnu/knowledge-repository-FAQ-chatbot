import os
from dotenv import load_dotenv
from rag_pipeline import RAGPipeline

load_dotenv()

def main():
    print("=" * 60)
    print("🤖 Multimodal FAQ Chatbot (Multi-PDF Support)")
    print("=" * 60)
    
    # Option 1: Auto-detect all PDFs in folder
    pdf_files = [f for f in os.listdir('.') if f.endswith('.pdf')]
    
    if pdf_files:
        print(f"\n📁 Found {len(pdf_files)} PDF(s):")
        for i, pdf in enumerate(pdf_files, 1):
            print(f"   {i}. {pdf}")
        
        use_all = input("\n Process ALL PDFs? (y/n, default: y): ").strip().lower()
        
        if use_all == 'y' or use_all == '':
            pdf_paths = pdf_files
        else:
            # Select specific PDFs
            selected = input("Enter PDF numbers (comma-separated, e.g., 1,3): ")
            indices = [int(x.strip())-1 for x in selected.split(',')]
            pdf_paths = [pdf_files[i] for i in indices]
    else:
        # Manual entry
        pdf_paths = input("Enter PDF paths (comma-separated): ").split(',')
        pdf_paths = [p.strip() for p in pdf_paths]
    
    print(f"\n📚 Processing {len(pdf_paths)} PDF(s):")
    for p in pdf_paths:
        print(f"   - {p}")
    
    # Build pipeline with multiple PDFs
    print("\n🔄 Building RAG pipeline (this takes 2-5 minutes)...")
    pipeline = RAGPipeline()
    pipeline.build(pdf_paths=pdf_paths, use_faq_optimized=True)
    
    # Start chat
    print("\n✅ Chatbot Ready!")
    print("Commands: /quit, /sources\n")
    
    show_sources = False
    
    while True:
        question = input("❓ You: ").strip()
        
        if question.lower() in ['/quit', 'q']:
            print("👋 Goodbye!")
            break
        elif question.lower() == '/sources':
            show_sources = not show_sources
            print(f"📚 Sources: {'ON' if show_sources else 'OFF'}")
            continue
        
        if show_sources:
            result = pipeline.ask_with_sources(question)
            print(f"\n🤖 {result['answer']}")
            print(f"\n📚 Sources: {result['num_sources']} retrieved")
        else:
            print(f"\n🤖 {pipeline.ask(question)}\n")

if __name__ == "__main__":
    main()