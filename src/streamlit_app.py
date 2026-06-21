"""
Streamlit Web Application for the RAG Document Q&A Bot.
Provides an elegant dashboard to upload PDFs, index them, and query them with visual citations.
"""
import os
import sys
import shutil
from pathlib import Path
import streamlit as st

# Add project root to path for relative imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set Streamlit Page Config BEFORE imports that might invoke streamlit elements
st.set_page_config(
    page_title="Document Q&A Bot (RAG)",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown(
    """
    <style>
    /* Main Layout Styling */
    .main-title {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0px;
        padding-bottom: 0px;
    }
    .subtitle {
        font-size: 1.15rem;
        color: #64748B;
        margin-bottom: 25px;
    }
    
    /* Custom Card Styling for Answers and Citations */
    .answer-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #3B82F6;
        border-radius: 8px;
        padding: 20px;
        margin-top: 15px;
        margin-bottom: 15px;
    }
    .citation-card {
        background-color: #F1F5F9;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 10px 15px;
        margin-bottom: 10px;
        font-size: 0.9rem;
    }
    .citation-file {
        font-weight: bold;
        color: #2563EB;
    }
    .citation-page {
        background-color: #DBEAFE;
        color: #1E40AF;
        padding: 2px 6px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .score-badge {
        background-color: #DCFCE7;
        color: #166534;
        padding: 2px 6px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.8rem;
        float: right;
    }
    
    /* Sidebar Styling */
    .sidebar-section {
        background-color: #F8FAFC;
        border-radius: 6px;
        padding: 12px;
        margin-bottom: 15px;
        border: 1px solid #E2E8F0;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Now import the config, ingest, and query logic
from src.config import (
    DATA_FOLDER,
    DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    GENERATION_MODEL
)
import src.config as app_config
from src.ingest import ingest_documents
from src.query import query_database, generate_grounded_answer

# Initialize Session State
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Verify directories
os.makedirs(DATA_FOLDER, exist_ok=True)
os.makedirs(DB_PATH, exist_ok=True)

# =====================================================================
# Sidebar Layout
# =====================================================================
st.sidebar.markdown("<h2 style='text-align: center; color: #1E3A8A; margin-top: 0;'>⚙️ Control Panel</h2>", unsafe_allow_html=True)

# 1. API Key Input / Override
st.sidebar.markdown("### 🔑 API Authentication")
env_key = os.getenv("GEMINI_API_KEY", "")
input_key = st.sidebar.text_input(
    "Enter Gemini API Key:",
    value=env_key if env_key else st.session_state.get("custom_api_key", ""),
    type="password",
    help="You can get a Gemini API key from Google AI Studio. This key is used for Embeddings and generation."
)

if input_key:
    # Update active config dynamically
    app_config.GEMINI_API_KEY = input_key
    st.session_state.custom_api_key = input_key
else:
    app_config.GEMINI_API_KEY = env_key

# Status Indicator
if app_config.GEMINI_API_KEY:
    st.sidebar.success("Gemini API Key: Ready ✅")
else:
    st.sidebar.error("Gemini API Key: Missing ❌")

# 2. Database Status & Collection Control
st.sidebar.markdown("### 🗃️ Database Status")

def get_indexed_files():
    if os.path.exists(DATA_FOLDER):
        return [f for f in os.listdir(DATA_FOLDER) if f.lower().endswith(".pdf")]
    return []

indexed_files = get_indexed_files()
db_exists = os.path.exists(DB_PATH) and len(os.listdir(DB_PATH)) > 0

st.sidebar.markdown(
    f"""
    <div class="sidebar-section">
    <strong>Collection Name:</strong> <code>{COLLECTION_NAME}</code><br/>
    <strong>Files in data/:</strong> {len(indexed_files)}<br/>
    <strong>Vector Database:</strong> {'Active 🟢' if db_exists else 'Not Found 🔴'}
    </div>
    """,
    unsafe_allow_html=True
)

# 3. RAG Settings Configuration
st.sidebar.markdown("### 🛠️ Configuration Settings")
chunk_size = st.sidebar.slider("Chunk Size (characters)", 500, 2000, 1000, step=100)
chunk_overlap = st.sidebar.slider("Chunk Overlap (characters)", 50, 500, 200, step=50)
top_k = st.sidebar.slider("Top K Retrieved Chunks", 1, 5, 3)

# Update config configurations dynamically
app_config.CHUNK_SIZE = chunk_size
app_config.CHUNK_OVERLAP = chunk_overlap
app_config.TOP_K_RESULTS = top_k

# Ingestion Button
st.sidebar.markdown("### ⚙️ Index Pipeline")
if st.sidebar.button("🚀 Ingest / Re-index Documents", use_container_width=True):
    if not app_config.GEMINI_API_KEY:
        st.sidebar.error("Please configure your Gemini API Key first!")
    else:
        with st.spinner("Processing documents (Extracting, Chunking, Embedding)..."):
            try:
                # Direct trigger
                ingest_documents()
                st.sidebar.success("Ingestion successful! Database updated.")
                st.rerun()
            except Exception as e:
                st.sidebar.error(f"Ingestion failed: {e}")

# =====================================================================
# Main Application Layout
# =====================================================================
col1, col2 = st.columns([7, 3])

with col1:
    st.markdown("<h1 class='main-title'>🤖 AI Document Q&A Bot</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Retrieval-Augmented Generation (RAG) system grounded on your PDFs using Gemini Flash & ChromaDB</p>", unsafe_allow_html=True)

with col2:
    # Quick clear button for chat history
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

# --- Section 1: PDF Document Manager ---
with st.expander("📁 PDF Document Manager & Uploader", expanded=False):
    st.markdown("### Upload new PDFs to the Corpus")
    uploaded_files = st.file_uploader(
        "Choose PDF file(s) to add to the RAG database:",
        type=["pdf"],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        files_saved = 0
        for uploaded_file in uploaded_files:
            target_path = Path(DATA_FOLDER) / uploaded_file.name
            with open(target_path, "wb") as f:
                shutil.copyfileobj(uploaded_file, f)
            files_saved += 1
        
        if files_saved > 0:
            st.success(f"Successfully saved {files_saved} file(s) into '{DATA_FOLDER}'!")
            st.warning("👉 Click 'Ingest / Re-index Documents' in the sidebar to process these new files into ChromaDB.")
            
    # List current files
    st.markdown("### Currently Available Documents")
    files = get_indexed_files()
    if files:
        for idx, file in enumerate(files, 1):
            file_path = os.path.join(DATA_FOLDER, file)
            size_mb = os.path.getsize(file_path) / (1024 * 1024)
            st.write(f"📄 **{idx}. {file}** ({size_mb:.2f} MB)")
    else:
        st.info("No PDF files available in the database. Please upload or generate some.")

# --- Section 2: Interactive Chat ---
st.markdown("### 💬 Ask the Bot")

# Form for user input
with st.form(key="query_form", clear_on_submit=False):
    user_query = st.text_input(
        "Enter your question regarding the document contents:",
        placeholder="e.g., What is Retrieval-Augmented Generation and what are its components?"
    )
    submit_button = st.form_submit_button(label="Submit Question")

if submit_button and user_query:
    # Perform validation checks
    if not app_config.GEMINI_API_KEY:
        st.error("Please configure your Gemini API Key in the control panel sidebar before searching.")
    elif not db_exists:
        st.error("Vector database not found. Please click 'Ingest / Re-index Documents' in the sidebar control panel first.")
    else:
        with st.spinner("Retrieving document chunks and synthesizing answer..."):
            try:
                # 1. Query the database
                retrieved_chunks = query_database(user_query, top_k=top_k)
                
                if not retrieved_chunks:
                    st.warning("No matching content found in the documents.")
                else:
                    # 2. Generate grounded answer
                    result = generate_grounded_answer(user_query, retrieved_chunks)
                    
                    # 3. Add to chat history (newest first or appended)
                    st.session_state.chat_history.append({
                        "question": user_query,
                        "answer": result["answer"],
                        "citations": result["citations"],
                        "context": result["context"]
                    })
            except Exception as e:
                st.error(f"Failed to fetch answer: {e}")

# Display Chat History
if st.session_state.chat_history:
    st.markdown("### 📜 Conversation History")
    
    # Iterate in reverse chronological order (newest on top)
    for chat_idx, chat in enumerate(reversed(st.session_state.chat_history)):
        st.markdown(f"**👤 Question:** {chat['question']}")
        
        # Display the formatted Answer
        st.markdown(
            f"""
            <div class="answer-card">
                <strong>🤖 Answer:</strong><br/>
                {chat['answer'].replace(chr(10), '<br/>')}
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Display Citations
        citations = chat["citations"]
        if citations:
            st.markdown("**📌 Citations (Grounded Sources):**")
            cols = st.columns(len(citations) if len(citations) < 4 else 3)
            for idx, cite in enumerate(citations):
                col_idx = idx % len(cols)
                with cols[col_idx]:
                    st.markdown(
                        f"""
                        <div class="citation-card">
                            <span class="score-badge">{cite['score']*100:.1f}% Match</span>
                            📄 <span class="citation-file">{cite['source']}</span><br/>
                            <span class="citation-page">Page {cite['page']}</span>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
        else:
            st.info("No sources were cited for this response (answer not found in context).")
            
        # Collapsible context explorer
        with st.expander("📋 View Retrieved Raw Context Chunks", expanded=False):
            for chunk_idx, chunk in enumerate(chat["context"], start=1):
                st.markdown(
                    f"**Chunk {chunk_idx}:** {chunk['metadata']['source']} (Page {chunk['metadata']['page']}) - "
                    f"Similarity Score: {chunk['score']*100:.1f}%"
                )
                st.code(chunk["text"], language="text")
                st.markdown("---")
        
        st.markdown("---")
else:
    # Helpful setup guides for first-time use
    st.markdown("#### Quick-Start Sample Questions to Try:")
    sample_col1, sample_col2, sample_col3 = st.columns(3)
    with sample_col1:
        st.info("💡 **What is RAG?**\n\nRetrieves document details for the LLM.")
    with sample_col2:
        st.info("💡 **How does ChromaDB store data?**\n\nUses collections with cosine distance metrics.")
    with sample_col3:
        st.info("💡 **What are Python 3.11 features?**\n\nAdaptive bytecode execution, tracebacks, etc.")
