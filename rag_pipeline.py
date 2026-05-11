"""
RAG Pipeline - Main module that orchestrates extraction, summarization, and retrieval
"""
import os
import uuid
import base64
import re
from dotenv import load_dotenv

# Local modules
from extractor import extract_multiple_pdfs
from summarizer import Summarizer

# LangChain Classic imports
from langchain_classic.retrievers import MultiVectorRetriever
from langchain_classic.storage import InMemoryStore

# LangChain Community imports
from langchain_chroma import Chroma

# LangChain Core imports
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

# LangChain OpenAI imports
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI

load_dotenv()

class RAGPipeline:
    def __init__(self, api_key=None):
        """Initialize RAG pipeline"""
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
        self.retriever = None
        self.chain = None
        self.vectorstore = None
        self.summarizer = Summarizer(api_key)
        self.store = InMemoryStore()
        self.id_key = "doc_id"
    
    def create_multi_vector_retriever(self, text_summaries, texts, 
                                       table_summaries, tables, 
                                       image_summaries, images):
        """Create retriever that indexes summaries, but returns raw content"""
        self.store = InMemoryStore()
        id_key = "doc_id"
        
        self.vectorstore = Chroma(
            collection_name="faq_rag",
            embedding_function=OpenAIEmbeddings()
        )
        
        retriever = MultiVectorRetriever(
            vectorstore=self.vectorstore,
            docstore=self.store,
            id_key=id_key,
        )
        
        def add_documents(retriever, doc_summaries, doc_contents):
            if not doc_summaries or not doc_contents:
                return
            
            doc_ids = [str(uuid.uuid4()) for _ in doc_contents]
            
            summary_docs = [
                Document(page_content=s, metadata={id_key: doc_ids[i]})
                for i, s in enumerate(doc_summaries)
            ]
            
            retriever.vectorstore.add_documents(summary_docs)
            retriever.docstore.mset(list(zip(doc_ids, doc_contents)))
        
        add_documents(retriever, text_summaries, texts)
        add_documents(retriever, table_summaries, tables)
        add_documents(retriever, image_summaries, images)
        
        print(f"✅ Multi-Vector Retriever created!")
        print(f"   - Text docs: {len(texts)}")
        print(f"   - Table docs: {len(tables)}")
        print(f"   - Image docs: {len(images)}")
        
        return retriever
    
    def add_to_retriever(self, summaries, contents, source="unknown"):
        """Add documents to existing retriever (for CSV data) with source tracking"""
        if not self.retriever:
            print("⚠️ Retriever not initialized. Call build() first.")
            return
        
        doc_ids = [str(uuid.uuid4()) for _ in contents]
        
        summary_docs = [
            Document(
                page_content=s, 
                metadata={
                    self.id_key: doc_ids[i],
                    "source": "csv",
                    "source_name": source,
                    "type": "tabular_data"
                }
            )
            for i, s in enumerate(summaries)
        ]
        
        self.retriever.vectorstore.add_documents(summary_docs)
        self.retriever.docstore.mset(list(zip(doc_ids, contents)))
        
        print(f"✅ Added {len(contents)} documents from source: {source}")
    
    def add_csv_data(self, csv_path):
        """Add CSV data to the knowledge base"""
        import pandas as pd
        
        filename = os.path.basename(csv_path)
        print(f"📊 Processing CSV: {filename}")
        
        df = pd.read_csv(csv_path)
        texts = []
        
        # Convert CSV rows to text format with source info
        for idx, row in df.iterrows():
            text = f"Data from {filename} - Row {idx + 1}: "
            row_text = []
            for col, val in row.items():
                if pd.notna(val):
                    row_text.append(f"{col}: {val}")
            text += ", ".join(row_text)
            texts.append(text)
        
        print(f"   📝 Created {len(texts)} text entries from CSV")
        
        # Add to existing retriever without summarization (saves credits)
        self.add_to_retriever(texts, texts, source=filename)
        
        print(f"✅ CSV data added successfully from {filename}!")
        return len(texts)
    
    def create_rag_chain(self):
        """Create the RAG chain"""
        
        def split_image_text_types(docs):
            b64_images = []
            texts = []
            
            for doc in docs:
                if isinstance(doc, Document):
                    doc = doc.page_content
                texts.append(doc)
            
            return {"images": b64_images, "texts": texts}
        
        def img_prompt_func(data_dict):
            formatted_texts = "\n".join(data_dict["context"]["texts"])
            messages = []
            
            # Add images
            if data_dict["context"]["images"]:
                for image in data_dict["context"]["images"]:
                    messages.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image}"}
                    })
            
            # UPDATED PROMPT - Explicitly includes Product_Info PDF for product definitions
            text_message = {
                "type": "text",
                "text": (
                    "You are a precise data analyst. Answer ONLY from the given context.\n\n"
                    "**IMPORTANT: SOURCE DOCUMENTS**\n"
                    "- For product definitions (LPG, MS/Petrol, Diesel, ATF, SKO, Naphtha, Bitumen): use the Product_Info.pdf\n"
                    "- For PMUY questions: use Table 11 from LPG Profile Report\n"
                    "- For natural gas consumption: use sample.pdf state-wise table\n\n"
                    "**PRODUCT INFORMATION FROM Product_Info.pdf:**\n"
                    "- LPG: Liquefied Petroleum Gas, chemical formula C3H8 (Propane) and C4H10 (Butane)\n"
                    "- MS (Motor Spirit/Petrol): Fuel for spark ignition engines\n"
                    "- HSD (High Speed Diesel): Fuel for compression ignition engines\n"
                    "- ATF (Aviation Turbine Fuel): Fuel for jet aircraft\n\n"
                    "**RESPONSE FORMAT:**\n"
                    "1. For definitions: Provide full form, composition, and key properties\n"
                    "2. For 'lowest N' questions: List ALL N items (e.g., lowest 5 = 5 states)\n"
                    "3. Format as numbered list: 1. State Name: Value\n\n"
                    f"Question: {data_dict['question']}\n\n"
                    f"Context:\n{formatted_texts}"
                )
            }
            messages.append(text_message)
            return [HumanMessage(content=messages)]
        
        model = ChatOpenAI(temperature=0, model="gpt-4o", max_tokens=1024)
        
        chain = (
            {
                "context": self.retriever | RunnableLambda(split_image_text_types),
                "question": RunnablePassthrough(),
            }
            | RunnableLambda(img_prompt_func)
            | model
            | StrOutputParser()
        )
        
        return chain
    
    def build(self, pdf_paths, use_faq_optimized=True):
        """Build the complete RAG pipeline"""
        print("=" * 60)
        print("🔨 Building RAG Pipeline")
        print("=" * 60)
        
        print("\n📄 Step 1: Extracting content from PDFs...")
        extracted_data = extract_multiple_pdfs(pdf_paths)
        
        print("\n📝 Step 2: Generating summaries with GPT-4...")
        summaries = self.summarizer.summarize_all(extracted_data, use_faq_optimized)
        
        print("\n🔍 Step 3: Creating Multi-Vector Retriever...")
        self.retriever = self.create_multi_vector_retriever(
            summaries["text_summaries"],
            extracted_data["texts"],
            summaries["table_summaries"],
            extracted_data["tables"],
            summaries["image_summaries"],
            summaries["images_base64"]
        )
        
        print("\n⛓️ Step 4: Creating RAG chain...")
        self.chain = self.create_rag_chain()
        
        print("\n✅ RAG Pipeline ready!")
        return self
    
    def ask(self, question):
        """Ask a question"""
        if not self.chain:
            return "Please build the pipeline first by calling build()"
        
        try:
            answer = self.chain.invoke(question)
            return answer
        except Exception as e:
            return f"Error: {str(e)}"
    
    def ask_with_sources(self, question):
        """Ask and show retrieved sources"""
        if not self.retriever:
            return {"error": "Please build the pipeline first"}
        
        docs = self.retriever.invoke(question)
        answer = self.chain.invoke(question)
        
        sources = []
        for doc in docs:
            if isinstance(doc, Document) and hasattr(doc, 'metadata'):
                source = doc.metadata.get('source_name', 'unknown')
                if source != 'unknown':
                    sources.append(source)
        
        unique_sources = list(dict.fromkeys(sources))[:3]
        
        return {
            "answer": answer,
            "sources": unique_sources,
            "num_sources": len(docs)
        }