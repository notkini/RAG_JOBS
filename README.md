Job Application Tracker RAG (Phases 1–3)
A Retrieval-Augmented Generation (RAG) system that processes your resume, splits it into semantic chunks, converts those chunks into vector embeddings, and stores them in a vector database (ChromaDB) for powerful semantic search.

🚀 Project Structure (Phases 1–3)
text
job-application-rag/
├── data/
│   └── resume.pdf      # Place your resume PDF here
├── chroma_db/          # ChromaDB vector database (auto-generated)
├── test_phase1.py      # Phase 1: Basic resume loading and chunking
├── test_phase2.py      # Phase 2: Resume to vector embeddings
├── test_phase3.py      # Phase 3: Storing and searching embeddings in ChromaDB
├── .env                # Store environment variables (resume path, API keys)
├── requirements.txt    # All dependencies for environment setup
└── ...
✅ Setup Instructions
Clone the repo and open in VSCode

Create a virtual environment (Windows):

text
python -m venv venv
venv\Scripts\activate
Install core dependencies for Phases 1–3:

text
pip install -r requirements.txt
Place your resume PDF in data/ and update .env if needed:

text
RESUME_PATH=data/resume.pdf
🟡 Phase 1: Resume Loading & Chunking
Loads your resume PDF using LangChain

Splits resume into manageable text chunks for processing

Run:

text
python test_phase1.py
You should see your resume’s text and how it’s chunked.

🟡 Phase 2: Embedding Generation
Converts each chunk of your resume into a 384-dimensional semantic vector using Sentence-Transformers.

Vectors encode the meaning for similarity comparison!

Run:

text
python test_phase2.py
You’ll see text previews, embedding shapes, and example vectors.

🟡 Phase 3: ChromaDB Vector Database Storage
Stores each embedding in ChromaDB (local vector DB)

Lets you search your resume semantically using queries (e.g. "Python experience", "data skills")

Run:

text
python test_phase3.py
You’ll see each chunk stored, and test queries with matching resume sections and similarity scores.

⚡ Troubleshooting
ChromaDB warnings about telemetry can be ignored.

Use only compatible package versions (see requirements.txt).

If queries show high distances or poor matches, verify your chunking and resume content.

📚 Next Steps
Phase 4: Job posting matching and scoring

Phase 5: Cover letter generation

...and more!

Built with: LangChain, Sentence-Transformers, ChromaDB, Python
Project by: Aditya Kinikar
Phases 1–3: Resume → Chunks → Embeddings → Database → Search# RAG_JOBS
