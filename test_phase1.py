from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

print("=== PHASE 1: Resume Loading Test ===\n")

# Load resume
resume_path = os.getenv("RESUME_PATH", "data/resume.pdf")
print(f"Loading resume from: {resume_path}\n")

try:
    loader = PyPDFLoader(resume_path)
    documents = loader.load()
    
    print(f"✓ Successfully loaded {len(documents)} page(s)\n")
    
    # Display ENTIRE resume
    print("="*60)
    print("COMPLETE RESUME TEXT:")
    print("="*60)
    for i, doc in enumerate(documents):
        print(f"\n--- Page {i+1} ---")
        print(doc.page_content)
    print("="*60)
    
    # Test chunking
    print("\n=== Testing Text Chunking ===\n")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(documents)
    
    print(f"✓ Resume split into {len(chunks)} chunks\n")
    
    # Show all chunks
    for i, chunk in enumerate(chunks):
        print("="*60)
        print(f"Chunk {i+1}:")
        print("="*60)
        print(chunk.page_content)
        print(f"\n[Length: {len(chunk.page_content)} characters]\n")
    
    print("\n✓✓✓ PHASE 1 COMPLETE! ✓✓✓")
    print("Your resume loads and chunks successfully!")
    
except FileNotFoundError:
    print(f"❌ ERROR: Resume not found at {resume_path}")
    print("\nPlease make sure:")
    print("1. Your resume PDF is in the 'data/' folder")
    print("2. The filename in .env matches your actual file")
    
except Exception as e:
    print(f"❌ ERROR: {e}")
