"""
Command Line Interface (CLI) for the RAG Document Q&A Bot.
Provides an interactive session to ask questions and view grounded answers with citations.
"""
import os
import sys

# Add project root to path for execution if run directly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    GEMINI_API_KEY,
    DATA_FOLDER,
    DB_PATH,
    COLLECTION_NAME,
    TOP_K_RESULTS,
    validate_config
)
from src.ingest import ingest_documents
from src.query import query_database, generate_grounded_answer

def print_banner():
    """
    Prints a professional CLI banner for the application.
    """
    print("=" * 70)
    print("        🤖 AI DOCUMENT Q&A BOT (RAG ARCHITECTURE) 🤖        ")
    print("=" * 70)
    print("  Type your questions below to get answers grounded in your PDFs.")
    print("  Available Commands:")
    print("    • help   - Explain RAG and list available commands")
    print("    • list   - List documents in the 'data/' folder")
    print("    • ingest - Parse, chunk, embed, and store PDFs in the database")
    print("    • clear  - Clear the screen")
    print("    • quit   - Exit the chatbot session (or type 'exit')")
    print("=" * 70)

def print_help():
    """
    Prints documentation explaining RAG and active configurations.
    """
    print("\n--- 📖 How it Works (RAG Architecture) ---")
    print("1. Retrieval: Your question is embedded into a 768-dimension vector.")
    print("2. Search: The database finds the top chunks using Cosine Similarity.")
    print("3. Generation: Gemini Flash receives the chunks and question to formulate an answer.")
    print("4. Citation: Source document name and page number are cited.")
    print("\n--- ⚙️ Current Configuration ---")
    print(f"  • Documents Location: {DATA_FOLDER}")
    print(f"  • Database Location:  {DB_PATH}")
    print(f"  • Active Collection:  {COLLECTION_NAME}")
    print(f"  • Retrieved Chunks (k): {TOP_K_RESULTS}")
    print(f"  • API Key Configured: {'Yes' if GEMINI_API_KEY else 'No'}")
    
    # List actual PDFs
    print("\n--- 📄 Available Documents inside 'data/' ---")
    if os.path.exists(DATA_FOLDER):
        files = [f for f in os.listdir(DATA_FOLDER) if f.lower().endswith(".pdf")]
        if files:
            for idx, file in enumerate(files, 1):
                size_kb = os.path.getsize(os.path.join(DATA_FOLDER, file)) / 1024
                print(f"  {idx}. {file} ({size_kb:.1f} KB)")
        else:
            print("  No PDF documents found in the 'data/' folder.")
    else:
        print("  Data folder does not exist yet.")
    print("=" * 70)

def list_documents():
    """
    Prints list of documents in the data folder.
    """
    print("\n--- PDF Documents in data/ Folder ---")
    if not os.path.exists(DATA_FOLDER):
        print("Error: data/ directory not found.")
        return
    files = [f for f in os.listdir(DATA_FOLDER) if f.lower().endswith(".pdf")]
    if not files:
        print("No PDF files found. Copy PDF files into the data/ folder to ingest.")
    for idx, f in enumerate(files, 1):
        print(f" [{idx}] {f}")
    print()

def check_db_exists() -> bool:
    """
    Helper to check if the database path and collection folder exist.
    """
    if not os.path.exists(DB_PATH) or not os.listdir(DB_PATH):
        return False
    return True

def main_loop():
    """
    Main interactive chatbot loop.
    """
    print_banner()
    
    # 1. Warm check if DB exists. If not, suggest running ingestion.
    if not check_db_exists():
        print("\n⚠️  WARNING: Database not found or empty.")
        print("👉 You must run the ingestion pipeline to parse documents first.")
        print("   Type 'ingest' to process documents automatically right now.")
        print("=" * 70)
        
    while True:
        try:
            # Command Prompt
            user_input = input("\nAsk a question > ").strip()
            
            # Skip empty entries
            if not user_input:
                continue
                
            # Parse Commands
            cmd = user_input.lower()
            if cmd in ["quit", "exit"]:
                print("\nGoodbye! Have a great day! 👋")
                break
            elif cmd == "help":
                print_help()
                continue
            elif cmd == "list":
                list_documents()
                continue
            elif cmd == "clear":
                os.system("cls" if os.name == "nt" else "clear")
                print_banner()
                continue
            elif cmd == "ingest":
                print("\n⚙️ Starting Document Ingestion Pipeline...")
                try:
                    ingest_documents()
                except Exception as e:
                    print(f"❌ Ingestion failed: {e}")
                continue
                
            # If API key is missing, explain how to set it before querying
            if not GEMINI_API_KEY:
                print("❌ Error: GEMINI_API_KEY environment variable is missing.")
                print("   Please add GEMINI_API_KEY=your_key in a '.env' file in the project root.")
                continue
                
            # 2. RAG Execution: Retrieval
            print("🔍 Searching database for matching document sections...")
            try:
                retrieved_chunks = query_database(user_input, top_k=TOP_K_RESULTS)
            except ValueError as e:
                # Triggers when database is empty
                print(f"\n⚠️  Search error: {e}")
                continue
            except Exception as e:
                print(f"\n❌ Error during search: {e}")
                continue
                
            if not retrieved_chunks:
                print("⚠️  No relevant sections were found in the database.")
                continue
                
            # 3. RAG Execution: Generation
            print("🧠 Synthesizing answer with Gemini Flash...")
            try:
                result = generate_grounded_answer(user_input, retrieved_chunks)
            except Exception as e:
                print(f"❌ Failed to generate answer: {e}")
                continue
                
            # 4. Display Results
            print("\n" + "—" * 70)
            print("📝 ANSWER:")
            print(result["answer"])
            print("—" * 70)
            
            # Display Citations
            citations = result["citations"]
            if citations:
                print("📌 CITATIONS:")
                for idx, cite in enumerate(citations, 1):
                    print(f"  [{idx}] File: {cite['source']} | Page: {cite['page']} (Similarity: {cite['score']*100:.1f}%)")
            else:
                print("📌 CITATIONS: None")
            print("—" * 70)
            
            # Display Retrieved Raw Chunks for Educational/Verification purposes
            show_chunks = input("Display retrieved text chunks? (y/n) > ").strip().lower()
            if show_chunks == "y":
                print("\n📋 RETRIEVED CHUNKS:")
                for idx, chunk in enumerate(result["context"], 1):
                    print(f"\n  [Chunk {idx}] Source: {chunk['metadata']['source']} (Page {chunk['metadata']['page']}) - Score: {chunk['score']*100:.1f}%")
                    print(f"  ID: {chunk['id']}")
                    print(f"  {'-'*40}")
                    print(f"  {chunk['text']}")
                print("—" * 70)
                
        except KeyboardInterrupt:
            print("\n\nGoodbye! Session closed via interrupt. 👋")
            break
        except Exception as e:
            print(f"\n❌ An unexpected error occurred: {e}")

if __name__ == "__main__":
    main_loop()
