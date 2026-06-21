"""
Query and Retrieval Module for the Document Q&A Bot.
Queries ChromaDB for relevant chunks and generates grounded answers using Gemini Flash.
"""
import os
import logging
from typing import List, Dict, Any
from google import genai
from google.genai import types
import chromadb

# Import configurations
from src.config import (
    DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    TOP_K_RESULTS,
    GEMINI_API_KEY,
    validate_config
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def get_genai_client() -> genai.Client:
    """
    Initializes and returns the Google GenAI SDK client.
    """
    validate_config()
    return genai.Client(api_key=GEMINI_API_KEY)

# =====================================================================
# Phase 8: Retrieval System
# =====================================================================
def query_database(question: str, top_k: int = TOP_K_RESULTS) -> List[Dict[str, Any]]:
    """
    Searches ChromaDB for the top_k chunks relevant to the user question.
    
    Args:
        question: The user's natural language query.
        top_k: Number of chunks to retrieve.
        
    Returns:
        A list of retrieved chunks with text, metadata, and distance scores.
    """
    validate_config()
    
    # Connect to persistent ChromaDB
    chroma_client = chromadb.PersistentClient(path=DB_PATH)
    
    try:
        # Load the collection
        collection = chroma_client.get_collection(name=COLLECTION_NAME)
    except Exception as e:
        logger.error(f"Failed to retrieve ChromaDB collection '{COLLECTION_NAME}': {e}")
        raise ValueError(
            f"Collection '{COLLECTION_NAME}' not found. "
            "Please run the ingestion pipeline (src/ingest.py) first to index the documents."
        )
    
    # 1. Convert question to vector embedding
    client = get_genai_client()
    try:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=question
        )
        question_embedding = response.embeddings[0].values
    except Exception as e:
        logger.error(f"Failed to generate embedding for question: {e}")
        raise e
        
    # 2. Query the collection using the embedding
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k
    )
    
    # Format and return the results
    retrieved_chunks = []
    
    # ChromaDB queries return lists of lists. Since we only sent 1 query embedding,
    # we take the 0th index of the results lists.
    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    
    for idx in range(len(ids)):
        # Calculate a similarity score. For cosine distance:
        # Score = 1 - distance (since distance = 1 - cosine_similarity for normalized vectors)
        distance = distances[idx]
        similarity_score = 1.0 - distance
        
        retrieved_chunks.append({
            "id": ids[idx],
            "text": documents[idx],
            "metadata": metadatas[idx],
            "score": round(similarity_score, 4)
        })
        
    return retrieved_chunks

# =====================================================================
# Phase 9 & 10: Strict Grounding Prompt & Gemini Answer Generation
# =====================================================================
def generate_grounded_answer(question: str, retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Constructs a grounding prompt, sends it to Gemini Flash,
    and returns the structured answer with citations.
    
    Args:
        question: User's natural language question.
        retrieved_chunks: Chunks returned from query_database.
        
    Returns:
        A dictionary containing:
        {
            "answer": "Grounded answer text...",
            "citations": [
                {"source": "report.pdf", "page": 5, "score": 0.82}
            ],
            "context": [list of retrieved chunks]
        }
    """
    client = get_genai_client()
    
    # Build context string for the prompt
    context_str = ""
    citations = []
    
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        source = chunk["metadata"]["source"]
        page = chunk["metadata"]["page"]
        text = chunk["text"]
        score = chunk["score"]
        
        context_str += f"--- CONTEXT BLOCK {idx} ---\n"
        context_str += f"Source: {source} (Page {page})\n"
        context_str += f"Content: {text}\n\n"
        
        # Track unique citations for referencing in the return output
        citation_info = {
            "source": source,
            "page": page,
            "score": score
        }
        if citation_info not in citations:
            citations.append(citation_info)
            
    # System Instructions representing our strict grounding prompt guidelines
    system_prompt = (
        "You are a professional document Q&A assistant.\n"
        "Use ONLY the provided context blocks to answer the user's question.\n"
        "Do not use external knowledge or make assumptions not supported by the context.\n"
        "If the answer is not present in the context, respond EXACTLY with:\n"
        "'I am sorry, but the provided documents do not contain the answer to your question.'\n"
        "Do not try to explain why or add any extra text if the answer is missing.\n\n"
        "When answering based on context blocks, always cite your sources within the text "
        "by mentioning the source file name and page number (e.g., [document1.pdf, Page 3]) "
        "at the end of sentences that use facts from that source."
    )
    
    # Construct User Message combining context and the actual question
    user_prompt = (
        f"Here is the context provided from the document corpus:\n\n"
        f"{context_str}\n"
        f"Based on the context above, please answer this question:\n"
        f"Question: {question}"
    )
    
    try:
        # Call Gemini Flash model
        response = client.models.generate_content(
            model=GENERATION_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.0,  # 0 temperature ensures deterministic, factual responses
            )
        )
        
        answer = response.text.strip()
        
        # If Gemini returned the exact fallback string, empty the citations list
        # since no text chunks actually provided the answer.
        fallback_msg = "I am sorry, but the provided documents do not contain the answer to your question."
        if fallback_msg in answer:
            citations = []
            
        return {
            "answer": answer,
            "citations": citations,
            "context": retrieved_chunks
        }
        
    except Exception as e:
        logger.error(f"Error during Gemini generation: {e}")
        raise e

if __name__ == "__main__":
    # Test script directly (will fail if GEMINI_API_KEY is not configured)
    print("Testing Query System...")
    try:
        test_question = "What is Retrieval-Augmented Generation?"
        print(f"Question: {test_question}")
        
        # 1. Retrieve chunks
        chunks = query_database(test_question, top_k=3)
        print(f"\nRetrieved {len(chunks)} chunks:")
        for idx, chunk in enumerate(chunks, 1):
            print(f"{idx}. {chunk['metadata']['source']} (Page {chunk['metadata']['page']}) - Score: {chunk['score']}")
            
        # 2. Generate answer
        result = generate_grounded_answer(test_question, chunks)
        print("\nGenerated Grounded Answer:")
        print(result["answer"])
        print("\nCitations:")
        print(result["citations"])
        
    except Exception as e:
        print(f"\nTest run error: {e}")
