"""
Configuration management module for the RAG Document Q&A Bot.
Loads environment variables from a .env file and sets up all parameters.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Find the project root folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from the .env file in the root directory
load_dotenv(dotenv_path=BASE_DIR / ".env")

# --- Directory Settings ---
# Where the input PDF files are stored
DATA_FOLDER = os.getenv("DATA_FOLDER", str(BASE_DIR / "data"))

# Where the persistent ChromaDB database is stored
DB_PATH = os.getenv("DB_PATH", str(BASE_DIR / "db"))

# --- Vector Database Settings ---
# The name of the collection in ChromaDB
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "document_qa_collection")

# --- Chunking Settings ---
# The character length of each chunk of text
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))

# The character overlap between consecutive chunks to maintain context
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# --- Retrieval Settings ---
# Number of relevant chunks to retrieve for each user question
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "3"))

# --- Gemini Model Settings ---
# Model used to generate 768-dimensional vector embeddings
EMBEDDING_MODEL = "gemini-embedding-001"

# Model used to generate final answers based on retrieved context
GENERATION_MODEL = "gemini-2.5-flash"

# --- Gemini API Key Validation ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

def validate_config():
    """
    Validates that necessary configuration and files are present.
    Helpful warning for beginners.
    """
    if not GEMINI_API_KEY:
        raise ValueError(
            "CRITICAL ERROR: GEMINI_API_KEY environment variable is not set.\n"
            "Please create a file named '.env' in the project root directory and add:\n"
            "GEMINI_API_KEY=your_actual_api_key_here\n"
            "You can get an API key from Google AI Studio (https://aistudio.google.com/)"
        )
    
    # Ensure directories exist
    os.makedirs(DATA_FOLDER, exist_ok=True)
    os.makedirs(DB_PATH, exist_ok=True)

# Run basic check on import
if __name__ == "__main__":
    print("--- Configuration Status ---")
    print(f"Base Directory:   {BASE_DIR}")
    print(f"Data Folder:      {DATA_FOLDER}")
    print(f"DB Path:          {DB_PATH}")
    print(f"Collection Name:  {COLLECTION_NAME}")
    print(f"Chunk Size:       {CHUNK_SIZE}")
    print(f"Chunk Overlap:    {CHUNK_OVERLAP}")
    print(f"Top K Results:    {TOP_K_RESULTS}")
    print(f"Embedding Model:  {EMBEDDING_MODEL}")
    print(f"Gen Model:        {GENERATION_MODEL}")
    print(f"API Key Set:      {'Yes' if GEMINI_API_KEY else 'No (Action required)'}")
    
    try:
        validate_config()
        print("Configuration is valid and ready to use!")
    except ValueError as e:
        print(f"\nConfiguration warning/error:\n{e}")
