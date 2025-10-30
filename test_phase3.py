from langchain_community.document_loaders import PyPDFLoader  # Fixed import
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from dotenv import load_dotenv
import os

load_dotenv()

print("=== PHASE 3: ChromaDB Storage Test ===\n")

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
print("Loading embedding model...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("✓ Model loaded!\n")

# Initialize ChromaDB
print("Initializing ChromaDB...")
client = chromadb.PersistentClient(path="./chroma_db")

# Delete old collection if exists
try:
    client.delete_collection("resume")
    print("✓ Cleared old resume data")
except:
    pass

# Create new collection
collection = client.get_or_create_collection("resume")
print("✓ ChromaDB collection created!\n")

# Store embeddings in ChromaDB
print("="*60)
print("Storing resume chunks in vector database...")
print("="*60)

for idx, chunk in enumerate(chunks):
    # Create embedding
    embedding = model.encode(chunk.page_content)
    
    # Store in ChromaDB
    collection.add(
        embeddings=[embedding.tolist()],
        documents=[chunk.page_content],
        ids=[f"resume_chunk_{idx}"]
    )
    
    print(f"\n✓ Stored Chunk {idx+1}")
    print(f"  ID: resume_chunk_{idx}")
    print(f"  Text preview: {chunk.page_content[:80]}...")

print("\n" + "="*60)
print("Testing retrieval from database...")
print("="*60)

# Test querying the database
test_queries = [
    "Python programming experience",
    "data analysis skills",
    "machine learning projects"
]

for query in test_queries:
    print(f"\n🔍 Query: '{query}'")
    print("-" * 60)
    
    # Get query embedding
    query_embedding = model.encode(query)
    
    # Search in ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=2  # Get top 2 matches
    )
    
    # Display results
    for i, doc in enumerate(results['documents'][0]):
        print(f"\nMatch {i+1} (Rank {i+1}):")
        print(f"Text: {doc[:120]}...")
        distance = results['distances'][0][i]
        print(f"Distance: {distance:.4f} (lower = better match)")
        
        # Check if it's a good match
        if distance < 0.8:
            print("✓ STRONG MATCH")
        elif distance < 1.2:
            print("✓ Good match")
        else:
            print("⚠ Weak match")

print("\n" + "="*60)
print("✓✓✓ PHASE 3 COMPLETE! ✓✓✓")
print("="*60)
print("\nYour resume is now stored in ChromaDB!")
print("You can search it with natural language queries.")
print(f"Database location: ./chroma_db/")
print("\nWhat matters: Lower distance = better match!")
