import hashlib
import logging
import requests
import json
from typing import List, Dict, Any
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from pinecone import Pinecone, ServerlessSpec
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import google.generativeai as genai

# === CONFIG ===
INDEX_NAME = "lg-index-gemini"
EMBEDDING_MODEL = "models/text-embedding-004"
EMBEDDING_DIM = 768
BATCH_SIZE = 50
MAX_WORKERS = 8
TEXT_CHUNK_SIZE = 1000
TEXT_CHUNK_OVERLAP = 200

PINECONE_API_KEY = "pcsk_rFk4H_GH6HWkbePFmQ5LyuQLMqxN5BJJiaSyhpqSTPjYwt4VKvb3xzXNtkcqWgQCYP6Hc"
GOOGLE_API_KEY = "AIzaSyB8s7vaPasg8I2jJ3ZI7oGIsdjmsJ2okgA"

# === INIT ===
genai.configure(api_key=GOOGLE_API_KEY)
embedding_client = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    google_api_key=GOOGLE_API_KEY
)
pc = Pinecone(api_key=PINECONE_API_KEY)

# === PROCESSORS ===
class RecursiveSplitter:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=TEXT_CHUNK_SIZE,
            chunk_overlap=TEXT_CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", "! ", "? ", ", ", " "]
        )

class MarkdownArticleProcessor(RecursiveSplitter):
    def generate_id(self, text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()[:32]

    def process_markdown_article(self, article: Dict[str, Any]) -> List[Dict[str, Any]]:
        try:
            markdown_text = article.get("markdown", "")
            metadata = article.get("metadata", {})
            source_url = metadata.get("og:url") or metadata.get("ogUrl") or metadata.get("url") or "Unknown"

            # Constructing a base metadata block that will be embedded alongside the markdown text
            metadata_text = (
                f"Title: {metadata.get('title') or metadata.get('ogTitle') or 'Untitled'}\n"
                f"Description: {metadata.get('description') or metadata.get('ogDescription') or ''}\n"
                f"URL: {source_url}\n"
                f"Language: {metadata.get('language', 'lt-LT')}\n"
                f"Published: {metadata.get('article:published_time', '')}\n"
                f"Modified: {metadata.get('article:modified_time', '')}\n"
                f"Source: lazybuguru.lt\n"
            )

            # Combining metadata with the markdown content
            full_text = metadata_text + "\n\n" + markdown_text
            
            # Splitting the combined text into manageable chunks for embedding
            chunks = self.text_splitter.split_text(full_text)
            
            return [{
                "id": f"{self.generate_id(metadata.get('title') or 'Untitled')}-chunk{i}",
                "text": chunk,
                "metadata": metadata
            } for i, chunk in enumerate(chunks)]
        except Exception as e:
            logging.error(f"Error processing markdown article: {str(e)}")
            return []

# === INDEXING ===
class OptimizedPineconeIndexer:
    def __init__(self):
        self.index = self.initialize_index()

    def initialize_index(self):
        if INDEX_NAME not in pc.list_indexes().names():
            pc.create_index(
                name=INDEX_NAME,
                dimension=EMBEDDING_DIM,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1")
            )
        return pc.Index(INDEX_NAME)

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        try:
            return embedding_client.embed_documents(texts)
        except Exception as e:
            logging.error(f"Embedding generation failed: {str(e)}")
            return []

    def process_batch(self, batch: List[Dict[str, Any]]):
        if not batch:
            return
        try:
            texts = [item["text"] for item in batch]
            embeddings = self.generate_embeddings(texts)
            if not embeddings:
                return
            vectors = [{
                "id": item["id"],
                "values": emb,
                "metadata": {**item["metadata"], "text": item["text"]}
            } for item, emb in zip(batch, embeddings)]
            for i in range(0, len(vectors), 100):
                self.index.upsert(vectors=vectors[i:i+100])
            logging.info(f"Processed batch of {len(batch)} chunks")
        except Exception as e:
            logging.error(f"Batch processing failed: {str(e)}")

# === FETCHER ===
def fetch_markdown_articles_from_file(file_path: str) -> List[Dict[str, Any]]:
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
            return data.get("data", [])
    except Exception as e:
        logging.error(f"Error reading JSON file: {str(e)}")
        return []

# === MAIN ===
def main():
    markdown_processor = MarkdownArticleProcessor()
    indexer = OptimizedPineconeIndexer()

    # Load data from the local JSON file
    file_path = 'nested_output.json'  # Update this with the path to your JSON file
    articles = fetch_markdown_articles_from_file(file_path)
    
    all_chunks = []

    for article in tqdm(articles, desc="Processing Markdown Articles"):
        all_chunks.extend(markdown_processor.process_markdown_article(article))

    for i in tqdm(range(0, len(all_chunks), BATCH_SIZE), desc="Indexing"):
        indexer.process_batch(all_chunks[i:i+BATCH_SIZE])

    logging.info(f"✅ Completed indexing {len(all_chunks)} markdown chunks")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    main()
