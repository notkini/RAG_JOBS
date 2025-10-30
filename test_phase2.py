from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import os

load_dotenv()

print("=== PHASE 2: Embeddings Test ===\n")

# Load and chunk resume
resume_path = os.getenv("RESUME_PATH", "data/resume.pdf")
print(f"Loading resume from: {resume_path}")

loader = PyPDFLoader(resume_path)
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)
chunks = text_splitter.split_documents(documents)

print(f"✓ Resume split into {len(chunks)} chunks\n")

# Initialize embedding model
print("Loading embedding model (this may take a minute)...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("✓ Embedding model loaded!\n")

# Create embeddings for each chunk
print("="*60)
print("Creating embeddings for resume chunks...")
print("="*60)

for i, chunk in enumerate(chunks):
    embedding = model.encode(chunk.page_content)
    
    print(f"\n--- Chunk {i+1} ---")
    print(f"Text preview: {chunk.page_content[:100]}...")
    print(f"Embedding shape: {embedding.shape}")
    print(f"Embedding type: {type(embedding)}")
    print(f"First 10 values: {embedding[:10]}")
    print(f"Vector length: {len(embedding)} dimensions")

print("\n" + "="*60)
print("✓✓✓ PHASE 2 COMPLETE! ✓✓✓")
print("="*60)
print("\nYour resume chunks are now vectors!")
print("These vectors can be compared to job descriptions.")
