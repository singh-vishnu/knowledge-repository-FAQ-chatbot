"""
Summarizer Module - Uses GPT-4 to generate summaries of extracted content
Exactly from your notebook with FAQ optimizations
"""

import os
import base64
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

class Summarizer:
    def __init__(self, api_key=None):
        """Initialize with OpenAI API key"""
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
        self.model = ChatOpenAI(temperature=0, model="gpt-4o")
        self.vision_model = ChatOpenAI(model="gpt-4o", max_tokens=1024)
    
    def create_table_summarizer(self):
        """Table summarizer from your notebook"""
        prompt_text = """You are an assistant tasked with summarizing tables for retrieval. 
        These summaries will be embedded and used to retrieve the raw table elements. 
        Give a concise summary of the table that is well optimized for retrieval. 
        Table: {element}"""
        
        prompt = ChatPromptTemplate.from_template(prompt_text)
        chain = {"element": lambda x: x} | prompt | self.model | StrOutputParser()
        return chain
    
    def create_text_summarizer(self):
        """Text summarizer from your notebook"""
        prompt_text = """You are an assistant tasked with summarizing text for retrieval. 
        These summaries will be embedded and used to retrieve the raw text elements. 
        Give a concise summary of the text that is well optimized for retrieval.
        Text: {element}"""
        
        prompt = ChatPromptTemplate.from_template(prompt_text)
        chain = {"element": lambda x: x} | prompt | self.model | StrOutputParser()
        return chain
    
    def create_faq_table_summarizer(self):
        """FAQ-optimized table summarizer"""
        prompt_text = """You are an assistant tasked with summarizing FAQ tables for retrieval.
        This table might contain: product specifications, pricing, comparisons, or step-by-step guides.
        
        Table: {element}
        
        Create a search-optimized summary that would help answer user questions."""
        
        prompt = ChatPromptTemplate.from_template(prompt_text)
        chain = {"element": lambda x: x} | prompt | self.model | StrOutputParser()
        return chain
    
    def create_faq_text_summarizer(self):
        """FAQ-optimized text summarizer"""
        prompt_text = """You are an assistant tasked with summarizing FAQ content for retrieval.
        Extract: 1) The main question/topic 2) Key answer points 3) Important keywords
        
        Content: {element}
        
        Create a concise, search-optimized summary:"""
        
        prompt = ChatPromptTemplate.from_template(prompt_text)
        chain = {"element": lambda x: x} | prompt | self.model | StrOutputParser()
        return chain
    
    def encode_image(self, image_path):
        """Getting the base64 string (from your notebook)"""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")
    
    def summarize_image(self, img_base64, prompt=None):
        """Make image summary using GPT-4 Vision - optimized for charts and data visualization"""
        if prompt is None:
            prompt = """You are a data analyst assistant. This image contains a chart, graph, or data visualization.

**Instructions:**
1. IDENTIFY the chart type (Bar chart, Line chart, Pie chart, Table, Map, etc.)
2. EXTRACT all numerical values, labels, and relationships visible
3. For trends: Describe direction, magnitude, and comparisons (e.g., "increased by X% from Y to Z")
4. For comparisons: List values being compared and their differences
5. IGNORE decorative elements, colors, fonts, and layout descriptions
6. OUTPUT as structured data when possible (e.g., "Value A: X, Value B: Y")

**Focus ONLY on the data and what it represents for question-answering.**"""
        
        msg = self.vision_model.invoke([
            HumanMessage(content=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}}
            ])
        ])
        return msg.content
    
    def generate_image_summaries(self, path):
        """
        Generate summaries for images (from your notebook)
        """
        img_base64_list = []
        image_summaries = []
        
        if not os.path.exists(path):
            print(f"⚠️ Path not found: {path}")
            return img_base64_list, image_summaries
        
        for img_file in sorted(os.listdir(path)):
            if img_file.endswith(".jpg") or img_file.endswith(".png"):
                img_path = os.path.join(path, img_file)
                base64_image = self.encode_image(img_path)
                img_base64_list.append(base64_image)
                image_summaries.append(self.summarize_image(base64_image))
                print(f"   📷 Summarized: {img_file}")
        
        return img_base64_list, image_summaries
    
    def summarize_all(self, extracted_data, use_faq_optimized=True):
        """Generate all summaries using LLM"""
        print("\n🤖 Generating summaries with GPT-4...")
        
        # Choose summarizers
        if use_faq_optimized:
            table_summarizer = self.create_faq_table_summarizer()
            text_summarizer = self.create_faq_text_summarizer()
        else:
            table_summarizer = self.create_table_summarizer()
            text_summarizer = self.create_text_summarizer()
        
        # Summarize tables
        print(f"   📊 Summarizing {len(extracted_data['tables'])} tables...")
        table_summaries = []
        if extracted_data["tables"]:
            table_summaries = table_summarizer.batch(extracted_data["tables"], {"max_concurrency": 5})
        
        # Summarize texts
        print(f"   📝 Summarizing {len(extracted_data['texts'])} text chunks...")
        text_summaries = []
        if extracted_data["texts"]:
            text_summaries = text_summarizer.batch(extracted_data["texts"], {"max_concurrency": 5})
        
        # Summarize images
        print(f"   🖼️ Generating image summaries...")
        all_images_base64 = []
        all_image_summaries = []
        
        for img_path in extracted_data["image_paths"]:
            img_base64_list, img_summaries = self.generate_image_summaries(img_path)
            all_images_base64.extend(img_base64_list)
            all_image_summaries.extend(img_summaries)
        
        print(f"✅ Summarization complete!")
        print(f"   - Table summaries: {len(table_summaries)}")
        print(f"   - Text summaries: {len(text_summaries)}")
        print(f"   - Image summaries: {len(all_image_summaries)}")
        
        return {
            "text_summaries": text_summaries,
            "table_summaries": table_summaries,
            "image_summaries": all_image_summaries,
            "images_base64": all_images_base64
        }
    
    # ============================================================
    # Properties for easy access to summarizers (FIXED INDENTATION)
    # ============================================================
    @property
    def text_summarizer(self):
        """Return text summarizer chain"""
        return self.create_faq_text_summarizer()

    @property  
    def table_summarizer(self):
        """Return table summarizer chain"""
        return self.create_faq_table_summarizer()