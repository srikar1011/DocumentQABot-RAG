"""
Ingestion Pipeline Module for the Document Q&A Bot.
Extracts text from PDFs, chunks it, embeds it using Gemini, and stores it in ChromaDB.
"""
import os
import logging
from typing import List, Dict, Any
from pathlib import Path
from pypdf import PdfReader
from tqdm import tqdm
from google import genai
import chromadb

# Import configurations
from src.config import (
    DATA_FOLDER,
    DB_PATH,
    COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
    GEMINI_API_KEY,
    validate_config
)

# Configure logging to print progress details to terminal
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Initialize the Gemini GenAI Client
# If GEMINI_API_KEY is defined in our env, genai.Client() automatically picks it up.
# Otherwise, we pass it explicitly.
def get_genai_client() -> genai.Client:
    """
    Initializes and returns the Google GenAI SDK client.
    """
    validate_config()
    return genai.Client(api_key=GEMINI_API_KEY)

# =====================================================================
# Phase 3: Document Extraction
# =====================================================================
def extract_text_from_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Extracts text page-by-page from a PDF file.
    
    Args:
        pdf_path: The filesystem path to the PDF file.
        
    Returns:
        A list of dictionaries, where each dictionary contains the text
        of a single page and associated metadata (source file, page number).
        Example:
        {
            "text": "Page content...",
            "metadata": {"source": "document.pdf", "page": 1}
        }
    """
    pdf_file = Path(pdf_path)
    filename = pdf_file.name
    pages_data = []
    
    try:
        # Initialize the PDF reader
        reader = PdfReader(pdf_path)
        total_pages = len(reader.pages)
        logger.info(f"Extracting text from '{filename}' ({total_pages} pages)...")
        
        # Loop through each page (1-indexed for reader-friendly page citations)
        for page_idx, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text and text.strip():
                # Clean up multiple whitespaces/newlines for cleaner chunking
                cleaned_text = " ".join(text.split())
                pages_data.append({
                    "text": cleaned_text,
                    "metadata": {
                        "source": filename,
                        "page": page_idx
                    }
                })
            else:
                logger.warning(f"Skipped page {page_idx} of '{filename}' because it contained no extractable text.")
                
    except Exception as e:
        logger.error(f"Failed to extract text from '{pdf_path}': {e}")
        
    return pages_data

# =====================================================================
# Phase 4: Text Chunking
# =====================================================================
def chunk_text(pages: List[Dict[str, Any]], chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> List[Dict[str, Any]]:
    """
    Divides page-by-page text into smaller overlapping chunks.
    Chunking is done page-by-page to guarantee that page-level citations remain accurate.
    
    Args:
        pages: The list of page-data dictionaries from extract_text_from_pdf.
        chunk_size: Maximum character length of each chunk.
        chunk_overlap: Overlap length (in characters) between consecutive chunks.
        
    Returns:
        A list of chunked text dictionaries with metadata:
        {
            "text": "Chunk text...",
            "metadata": {"source": "doc.pdf", "page": 3, "chunk_range": "0-1000"}
        }
    """
    chunks_data = []
    
    if chunk_overlap >= chunk_size:
        raise ValueError("Overlap size must be strictly smaller than chunk size.")
        
    for page in pages:
        text = page["text"]
        metadata = page["metadata"]
        text_length = len(text)
        
        # If the page text is shorter than the chunk size, keep it as a single chunk
        if text_length <= chunk_size:
            chunk_metadata = metadata.copy()
            chunk_metadata["chunk_range"] = f"0-{text_length}"
            chunks_data.append({
                "text": text,
                "metadata": chunk_metadata
            })
            continue
            
        # Sliding window logic to extract chunks with overlap
        start_char = 0
        while start_char < text_length:
            end_char = start_char + chunk_size
            chunk_text = text[start_char:end_char]
            
            chunk_metadata = metadata.copy()
            chunk_metadata["chunk_range"] = f"{start_char}-{min(end_char, text_length)}"
            
            chunks_data.append({
                "text": chunk_text,
                "metadata": chunk_metadata
            })
            
            # If the end of text is reached, stop
            if end_char >= text_length:
                break
                
            # Slide the window forward by chunk_size minus the overlap
            start_char += (chunk_size - chunk_overlap)
            
    return chunks_data

# =====================================================================
# Phase 5: Embeddings Generation
# =====================================================================
def generate_embeddings(texts: List[str], batch_size: int = 32) -> List[List[float]]:
    """
    Generates 768-dimensional vector embeddings for a list of text chunks.
    Uses Gemini API 'text-embedding-004' model in batches.
    
    Args:
        texts: A list of string texts to embed.
        batch_size: Number of texts to send in a single API request.
        
    Returns:
        A list of float lists representing the embeddings.
    """
    client = get_genai_client()
    embeddings = []
    
    logger.info(f"Generating embeddings for {len(texts)} chunks in batches of {batch_size}...")
    
    # Process texts in batches to comply with rate limits and reduce roundtrips
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding Progress"):
        batch = texts[i : i + batch_size]
        try:
            # Batch embedding API request
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=batch
            )
            
            # Extract embedding vector values
            for emb in response.embeddings:
                embeddings.append(emb.values)
                
        except Exception as e:
            logger.error(f"Error during batch embedding (range {i} to {i+batch_size}): {e}")
            raise e
            
    return embeddings

# =====================================================================
# Phase 6 & 7: ChromaDB Storage & Ingestion Pipeline
# =====================================================================
def ingest_documents():
    """
    Coordinates the end-to-end ingestion pipeline:
    1. Scan DATA_FOLDER for PDF documents.
    2. Extract page-by-page text.
    3. Chunk text with overlap.
    4. Generate embeddings using Gemini API.
    5. Save chunks, metadata, and embeddings to ChromaDB.
    """
    logger.info("Initializing Ingestion Pipeline...")
    validate_config()
    
    # Ensure there are PDFs to ingest
    pdf_files = [f for f in os.listdir(DATA_FOLDER) if f.lower().endswith(".pdf")]
    if not pdf_files:
        logger.warning(f"No PDF files found in '{DATA_FOLDER}'. Please upload PDFs or run generate_sample_pdfs.py first.")
        return
        
    logger.info(f"Found {len(pdf_files)} PDF document(s) to process: {pdf_files}")
    
    # Step 1 & 2: Extract text from all PDFs
    all_pages = []
    for filename in pdf_files:
        pdf_path = os.path.join(DATA_FOLDER, filename)
        pages = extract_text_from_pdf(pdf_path)
        all_pages.extend(pages)
        
    logger.info(f"Extracted {len(all_pages)} pages in total.")
    
    if not all_pages:
        logger.error("No text could be extracted from any of the documents. Aborting ingestion.")
        return
        
    # Step 3: Chunk the extracted text
    logger.info(f"Chunking pages (Chunk Size: {CHUNK_SIZE}, Overlap: {CHUNK_OVERLAP})...")
    all_chunks = chunk_text(all_pages, CHUNK_SIZE, CHUNK_OVERLAP)
    logger.info(f"Created {len(all_chunks)} text chunks.")
    
    # Separate documents and metadata for database insertion
    chunk_texts = [c["text"] for c in all_chunks]
    chunk_metadatas = [c["metadata"] for c in all_chunks]
    
    # Step 4: Generate Embeddings using Gemini
    embeddings = generate_embeddings(chunk_texts)
    
    # Step 5: Save to persistent ChromaDB database
    logger.info(f"Connecting to persistent ChromaDB client at '{DB_PATH}'...")
    chroma_client = chromadb.PersistentClient(path=DB_PATH)
    
    # Create or retrieve collection with Cosine distance metric
    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )
    
    # Generate unique IDs for each chunk
    # Format: filename_p{page_number}_c{chunk_index}
    ids = []
    for idx, metadata in enumerate(chunk_metadatas):
        sanitized_filename = metadata["source"].replace(" ", "_")
        page_num = metadata["page"]
        ids.append(f"{sanitized_filename}_p{page_num}_c{idx}")
        
    # Load data in ChromaDB
    logger.info(f"Writing {len(ids)} vectors and documents to ChromaDB collection '{COLLECTION_NAME}'...")
    collection.add(
        ids=ids,
        embeddings=embeddings,
        metadatas=chunk_metadatas,
        documents=chunk_texts
    )
    
    logger.info("Ingestion completed successfully! Database is persisted and ready for queries.")

if __name__ == "__main__":
    # Test the ingestion script directly
    try:
        ingest_documents()
    except Exception as e:
        logger.error(f"Ingestion pipeline failed: {e}")
