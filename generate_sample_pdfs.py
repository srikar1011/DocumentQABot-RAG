"""
Helper script to generate sample multi-page PDF documents for the Document Q&A Bot.
This ensures that the RAG pipeline can be tested immediately with relevant context.
"""
import os
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas

# Ensure data directory exists
os.makedirs("data", exist_ok=True)

class NumberedCanvas(canvas.Canvas):
    """
    Canvas to draw page numbers. This allows dynamic two-pass page numbering
    so that page numbers are correctly rendered as 'Page X of Y'.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_number(num_pages)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

    def draw_page_number(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 9)
        self.setFillColorCMYK(0, 0, 0, 0.6)  # Gray text
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(letter[0] - 54, 36, page_text)
        
        # Add a running header
        self.drawString(54, letter[1] - 36, "Document Q&A Bot - Sample Reference Corpus")
        self.setStrokeColorCMYK(0, 0, 0, 0.2)
        self.setLineWidth(0.5)
        self.line(54, letter[1] - 42, letter[0] - 54, letter[1] - 42)
        self.restoreState()

def create_pdf(filename, title, sections):
    """
    Generates a multi-page PDF document using Flowables.
    """
    pdf_path = os.path.join("data", filename)
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )
    
    styles = getSampleStyleSheet()
    
    # Custom Styles for better formatting
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=28,
        spaceAfter=15
    )
    
    h1_style = ParagraphStyle(
        'SectionH1',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=16,
        leading=20,
        spaceBefore=15,
        spaceAfter=8,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'BodyTextCustom',
        parent=styles['BodyText'],
        fontName='Helvetica',
        fontSize=10.5,
        leading=14,
        spaceAfter=10
    )
    
    story = []
    
    # Title
    story.append(Paragraph(title, title_style))
    story.append(Spacer(1, 15))
    
    for section_idx, (section_title, paragraphs) in enumerate(sections):
        if section_idx > 0:
            story.append(PageBreak())  # Force new section to start on a new page to test page citations
            
        story.append(Paragraph(section_title, h1_style))
        for p_text in paragraphs:
            story.append(Paragraph(p_text, body_style))
            
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Successfully generated: {pdf_path}")

# Document 1: Introduction to Retrieval-Augmented Generation (RAG)
doc1_sections = [
    ("1. What is RAG?", [
        "Retrieval-Augmented Generation (RAG) is an architectural pattern that enhances large language models (LLMs) by fetching relevant data from external sources and providing it as context along with the user's prompt. By using external documents, RAG systems ground LLM responses in verifiable facts, drastically reducing hallucinations.",
        "Traditional LLMs are constrained by their training cutoff dates and lack access to private enterprise data. RAG solves this limitation by acting as a bridge between user queries and proprietary knowledge bases. This architecture decouples the knowledge source from the model's parameters, making updates inexpensive since documents can be added or updated without retraining the LLM."
    ]),
    ("2. Components of a RAG Pipeline", [
        "A standard RAG pipeline is divided into two primary phases: Indexing and Querying.",
        "During the Indexing Phase, raw documents (like PDFs, HTML files, or Word files) are parsed to extract clean text. Since documents can be hundreds of pages long, the text is split into smaller, manageable pieces called chunks. These chunks are then converted into numerical representations known as vector embeddings using an embedding model. Finally, the chunks and their vector embeddings are stored in a specialized vector database like ChromaDB.",
        "In the Querying Phase, when a user asks a question, the question is converted into a vector using the same embedding model. The vector database performs a similarity search to retrieve the top-K document chunks that are semantically closest to the question. These chunks are stuffed into a prompt template as context, and sent to the LLM (like Gemini Flash) to generate a final grounded answer."
    ]),
    ("3. The Grounding and Citation Challenge", [
        "A successful RAG pipeline must establish credibility by providing precise citations. Citations prove the LLM is not fabricating answers out of thin air. By recording document metadata (such as the source file name and page number) during ingestion, the system can point users to the exact source page.",
        "If a question cannot be answered using the retrieved context, the system must strictly refuse to answer. Grounding prompts instruct the model to state its ignorance rather than hallucinating plausible-sounding but incorrect information. This behavior is crucial in industries like finance, healthcare, and law where accuracy is absolute."
    ])
]

# Document 2: Deep Dive into ChromaDB
doc2_sections = [
    ("1. Vector Databases for AI", [
        "Vector databases are designed to store, index, and query high-dimensional vector representations. Traditional databases search for exact matches or keywords, but AI applications need to query based on meaning, which is where vector similarity comes in.",
        "ChromaDB is a leading open-source vector database built specifically for developer productivity. It is lightweight, integrates perfectly with Python, and supports persistent storage on local disk, making it ideal for prototypes, small-scale deployments, and local offline processing."
    ]),
    ("2. Key Operations in ChromaDB", [
        "ChromaDB operates around the concept of 'Collections'. A collection is analogous to a table in a relational database or a directory of files. Each collection holds documents, embeddings, metadata dictionaries, and unique string IDs.",
        "The persistent client in ChromaDB is initialized using 'chromadb.PersistentClient(path)'. This stores data in a designated directory on disk. When querying, ChromaDB uses advanced indexing algorithms like HNSW (Hierarchical Navigable Small World) to perform rapid approximate nearest neighbor (ANN) searches, returning results in milliseconds."
    ]),
    ("3. Metadata Filtering and Scalability", [
        "ChromaDB allows developers to attach metadata (like key-value pairs) to each chunk. This is critical for filtering. For example, queries can be constrained to only look inside 'report_2024.pdf' or pages greater than 5.",
        "By persisting the DB to disk, ChromaDB ensures that the ingestion step only needs to be run once. On subsequent runs, the application simply connects to the existing DB, avoiding redundant API calls for generating embeddings, saving both time and API costs."
    ])
]

# Document 3: Google Gemini Models
doc3_sections = [
    ("1. Introduction to Gemini Flash", [
        "The Google Gemini API offers a family of multimodal models designed to handle text, code, images, audio, and video. Among these, the Gemini Flash model represents a major breakthrough in performance-to-cost ratio, providing fast response times and deep reasoning capabilities.",
        "Gemini Flash is particularly suited for high-throughput, low-latency tasks like retrieval-augmented generation. It possesses a massive context window, enabling it to ingest thousands of tokens of retrieved document chunks simultaneously, leading to highly accurate, contextual synthesis without truncating critical references."
    ]),
    ("2. Understanding text-embedding-004", [
        "Embeddings map words, sentences, or paragraphs to a high-dimensional vector space. In this space, texts with similar meanings are located close to one another.",
        "Google's 'text-embedding-004' is a state-of-the-art embedding model that outputs 768-dimensional vectors. It is highly optimized for semantic search, retrieval, and classification tasks. Unlike older models, text-embedding-004 handles complex multi-clause sentences and technical jargon with exceptional precision, capturing subtle semantic nuances."
    ]),
    ("3. Best Practices for the Google GenAI SDK", [
        "Google's official 'google-genai' SDK provides a modern, clean interface for interacting with Gemini models. The SDK simplifies client initialization and supports advanced configurations like system instructions, safety settings, and temperature parameters.",
        "When performing embedding generation, developers should use batching. The Gemini embedding API allows lists of text strings to be sent in a single payload. Batching reduces network overhead, respects rate limits, and speeds up the ingestion pipeline by several orders of magnitude."
    ])
]

# Document 4: Python 3.11 Features
doc4_sections = [
    ("1. Performance Boosts in Python 3.11", [
        "Python 3.11 is one of the most significant releases in the history of the language, boasting speed improvements of up to 10-60% compared to Python 3.10. This is achieved through the 'Faster CPython' project, which includes adaptive specialized interpreters that optimize bytecodes dynamically at runtime.",
        "In addition to raw speed, Python 3.11 introduces highly informative traceback errors. Tracebacks now point directly to the exact expression within a line that caused the error, making debugging nested dictionaries, complex math operations, and function calls significantly easier."
    ]),
    ("2. New Typing Features and Exception Groups", [
        "Python 3.11 continues to enhance typing capabilities by introducing features like 'Self' type annotation and 'LiteralString'. These features allow developers to construct highly robust, self-documenting codebases that prevent type mismatch errors during compile-time checks.",
        "Another major feature is 'Exception Groups', which allow multiple unrelated exceptions to be raised and handled simultaneously using the 'except*' syntax. This is particularly valuable for asynchronous programming and parallel processing tasks where multiple concurrent worker tasks might fail independently."
    ]),
    ("3. Modern Development Standard", [
        "For modern AI applications, Python 3.11 serves as the gold standard. It provides an optimal balance between execution speed, community package compatibility, and developer ergonomics.",
        "When building RAG systems, Python 3.11's performance enhancements speed up text parsing and local mathematical operations (like cosine similarity calculations), resulting in a smoother, more responsive user experience."
    ])
]

# Document 5: Effective Text Chunking Strategies
doc5_sections = [
    ("1. The Importance of Chunking", [
        "Large language models have finite input token limits, and embedding models work best when text is compact. If you feed an entire 50-page document into an embedding model, the resulting vector represents a vague, high-level summary, losing all specific facts and figures.",
        "To capture granular details, document text must be divided into smaller pieces called chunks. Finding the optimal chunk size is a balancing act: chunks must be large enough to contain complete thoughts and semantic context, but small enough to maintain precise semantic focus."
    ]),
    ("2. The Role of Overlap", [
        "When text is divided into chunks, sentences can get cut in half, dividing context. A fact like 'The project budget is $500,000' might have 'The project budget is' in Chunk 1 and '$500,000' in Chunk 2. Neither chunk contains the complete fact, leading to retrieval failures.",
        "To prevent context loss, developers introduce chunk overlap. By repeating a portion of the text (e.g., 200 characters or tokens) from the end of the previous chunk at the start of the next chunk, sentences are preserved in their entirety in at least one chunk. This overlap acts as a safety buffer for semantic continuity."
    ]),
    ("3. Tradeoffs in Chunk Configuration", [
        "Using a chunk size of 1000 characters with a 200-character overlap is a highly effective general-purpose setting. This configuration accommodates roughly 150 to 200 words per chunk, which is optimal for both the 'text-embedding-004' model and down-stream text synthesis.",
        "Larger chunks provide more context to the LLM but dilute embedding similarity. Smaller chunks are highly precise for retrieval but may lack surrounding context. Developers must choose chunk configurations based on document layout, density of information, and the user's typical question structure."
    ])
]

if __name__ == "__main__":
    print("Generating sample PDF files in './data'...")
    create_pdf("document1.pdf", "Retrieval-Augmented Generation (RAG)", doc1_sections)
    create_pdf("document2.pdf", "Deep Dive into ChromaDB: Vector Database for AI", doc2_sections)
    create_pdf("document3.pdf", "Google Gemini Models: Flash and Embeddings", doc3_sections)
    create_pdf("document4.pdf", "Python 3.11: Performance and Typing Features", doc4_sections)
    create_pdf("document5.pdf", "Effective Text Chunking Strategies in RAG", doc5_sections)
    print("All sample PDF files generated successfully!")
