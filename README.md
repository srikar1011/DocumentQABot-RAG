# AI Internship Assignment — Document Q&A Bot using RAG

A production-ready, modular, and beginner-friendly **Retrieval-Augmented Generation (RAG)** Document Question-Answering Bot built in Python. This bot processes PDF documents, chunks their content, generates dense vectors using Gemini's `text-embedding-004` model, indexes them in a persistent local vector database using **ChromaDB**, and generates strict, grounded answers with citations using **Gemini 2.5 Flash**.

---

## 📐 System Architecture

The following diagram illustrates how data flows through the RAG pipeline during both the **Indexing Phase** and the **Querying Phase**:

```mermaid
flowchart TD
    subgraph Indexing Phase [1. Indexing / Ingestion Phase]
        A[Raw PDF Documents] -->|Extract Text| B(PyPDF Reader)
        B -->|Page-by-Page Extraction| C(Clean Pages)
        C -->|Text Chunking size=1000, overlap=200| D(Text Chunks with Page Metadata)
        D -->|Batch Embed API| E(Gemini text-embedding-004)
        E -->|768-D Vectors| F[(Persistent ChromaDB Collection)]
        D -->|Save Metadata & Chunks| F
    end

    subgraph Querying Phase [2. Retrieval & Generation Phase]
        Q[User Natural Question] -->|Embed Query| G(Gemini text-embedding-004)
        G -->|Query Vector| H(Cosine Similarity Search)
        F -->|Search Index| H
        H -->|Retrieve Top-K Chunks| I(Context Blocks)
        I -->|Stuff into strict System Prompt| J(Grounding Prompt Constructor)
        Q --> J
        J -->|Prompt + Context| K(Gemini 2.5 Flash)
        K -->|Synthesized Grounded Answer| L(CLI / Streamlit UI)
        K -->|Formulate Citations| L
    end
```

---

## 🛠️ Tech Stack

*   **Language:** Python 3.11+
*   **Vector Database:** [ChromaDB](https://www.trychroma.com/) (using local disk persistence and Cosine Similarity)
*   **AI Models (Google Gemini API):**
    *   **Embeddings:** `text-embedding-004` (768 dimensions)
    *   **LLM:** `gemini-2.5-flash` (used with deterministic 0.0 temperature for strict facts)
*   **PDF Extraction:** `pypdf`
*   **Environment Settings:** `python-dotenv`
*   **Terminal Progress Visualization:** `tqdm`
*   **Web Dashboard UI:** `Streamlit`
*   **Sample Document Generation:** `reportlab`

---

## 📂 Project Directory Structure

```text
document-qa-bot/
├── .env                  # Configuration variables (API keys, path configurations)
├── .env.example          # Template environment variable guide
├── .gitignore            # Git exclusion definitions (excl. virtual env, db, and pdfs)
├── README.md             # Project documentation (this file)
├── requirements.txt      # Python dependencies list
├── generate_sample_pdfs.py # Helper script to generate testing PDF corpus
├── db/                   # Folder created automatically to house persistent ChromaDB database files
├── data/                 # Folder created to store source PDF documents to process
│   ├── document1.pdf
│   ├── document2.pdf
│   ├── document3.pdf
│   ├── document4.pdf
│   └── document5.pdf
└── src/                  # Application source package
    ├── __init__.py       # Package indicator
    ├── config.py         # Configuration settings & API key validation
    ├── ingest.py         # Document parsing, chunking, embedding, database ingestion
    ├── query.py          # Vector query execution, grounding prompt builder, Gemini integration
    └── main.py           # Command line interface interactive chat shell
```

---

## ⚙️ Quick Setup & Installation Guide

Follow these steps to set up and run the project locally on your system.

### 1. Clone or Open the Project
Ensure you are in the project folder:
```powershell
cd c:\Users\srika\OneDrive\Desktop\document-qa-bot
```

### 2. Set Up a Virtual Environment (Windows)
Create a clean virtual environment `.venv` using Python:
```powershell
python -m venv .venv
```
Activate the virtual environment:
*   **PowerShell:**
    ```powershell
    .venv\Scripts\Activate.ps1
    ```
*   **Command Prompt (cmd):**
    ```cmd
    .venv\Scripts\activate.bat
    ```

### 3. Install Dependencies
Install all required libraries inside the virtual environment:
```powershell
python -m pip install -r requirements.txt
```

### 4. Create and Configure Environment Variables
Copy `.env.example` to create your own `.env` file:
```powershell
copy .env.example .env
```
Open `.env` and add your **Gemini API Key**:
```text
GEMINI_API_KEY=your_actual_gemini_api_key_here
```
> [!NOTE]
> You can acquire a free Gemini API Key by logging into [Google AI Studio](https://aistudio.google.com/).

### 5. Generate Testing PDFs
If you don't have PDFs on hand, you can generate 5 sample documents containing detailed Python, RAG, Gemini, and database topics by running:
```powershell
python generate_sample_pdfs.py
```

---

## 🚀 Running the Application

### Option A: Interactive Command Line Interface (CLI)

Run the CLI chat shell to chat directly inside the terminal:
```powershell
python src/main.py
```
**Interactive Commands in CLI:**
*   `ingest` - Parses the PDF files and saves their embeddings in ChromaDB (Run this first!).
*   `list` - Lists current PDF files stored inside the `data/` directory.
*   `help` - Shows system configurations and files loaded.
*   `clear` - Clears the terminal screen.
*   `quit` or `exit` - Quits the CLI shell.

---

### Option B: Beautiful Streamlit Dashboard (Bonus UI)

Launch the modern Web Dashboard UI inside your browser:
```powershell
streamlit run src/streamlit_app.py
```
**Dashboard Features:**
1.  **Drag-and-Drop Uploader:** Upload new PDF documents directly to the corpus folder.
2.  **Indexing Controls:** Run document ingestion/re-indexing from the sidebar.
3.  **Config Settings:** Slide parameters for chunk sizes, overlap sizes, and Top-K results dynamically.
4.  **Citations & Score Badges:** Shows matching similarity percentages and exact PDF pages where the answers came from.
5.  **Interactive Explorer:** Collapse or expand the exact raw text blocks retrieved from ChromaDB that were sent to the LLM.

---

## 🧪 Testing with Sample Questions

After ingesting the sample documents, you can test the RAG grounding performance with these questions:

### 🟢 Questions the Bot Should Answer (Supported by Context):
1.  *What is Retrieval-Augmented Generation (RAG) and what are its components?*
    *   **Expectation:** Explains RAG, indexing, querying, citing `document1.pdf, Page 1` or `Page 2`.
2.  *How does ChromaDB store data and what is a Persistent Client?*
    *   **Expectation:** Explains collection databases and persistent initialization, citing `document2.pdf, Page 1` or `Page 2`.
3.  *What embedding model is used for semantic search in Gemini?*
    *   **Expectation:** Cites `text-embedding-004` from `document3.pdf, Page 2`.
4.  *What are the main performance boosts in Python 3.11?*
    *   **Expectation:** Explains adaptive bytecodes, tracebacks, citing `document4.pdf, Page 1`.
5.  *Why is overlap size important in text chunking?*
    *   **Expectation:** Explains sentence splitting and preventing context gaps, citing `document5.pdf, Page 2`.

### 🔴 Question the Bot MUST Refuse (NOT Supported by Context):
1.  *What is the capital of France?*
    *   **Expectation:** The bot must output EXACTLY:
        `I am sorry, but the provided documents do not contain the answer to your question.`
        (And must not list any citations or explain why).

---

## ⚠️ Known Limitations & Future Improvements

### Current Limitations:
*   **Simple Sliding Window Chunking:** Splits characters without analyzing sentence boundaries.
*   **Text Only:** Extracts text elements only (images, diagrams, and scanned tables inside PDFs are skipped).
*   **Offline Vector DB:** ChromaDB is run locally; it is not hosted in the cloud, limiting multi-user production scalability.

### Future Improvements:
*   **Semantic Chunking:** Use tokenizers to split text at natural sentence boundaries or semantic changes.
*   **Multimodal RAG:** Integrate Gemini Flash's vision capabilities to parse charts, figures, and layouts inside PDF documents.
*   **Hybrid Search:** Combine sparse keyword search (BM25) with dense vector search (cosine similarity) to enhance keyword accuracy.
