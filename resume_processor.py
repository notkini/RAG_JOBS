from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
import os

class ResumeProcessor:
    def __init__(self, resume_path):
        self.resume_path = resume_path
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.client = chromadb.PersistentClient(path="./chroma_db")
        
    def load_resume(self):
        """Load resume from PDF or TXT"""
        print(f"Loading resume from: {self.resume_path}")
        
        if not os.path.exists(self.resume_path):
            raise FileNotFoundError(f"Resume not found at {self.resume_path}")
        
        if self.resume_path.endswith('.pdf'):
            loader = PyPDFLoader(self.resume_path)
        else:
            from langchain_community.document_loaders import TextLoader
            loader = TextLoader(self.resume_path)
        
        documents = loader.load()
        
        # Split into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100
        )
        chunks = text_splitter.split_documents(documents)
        print(f"Resume split into {len(chunks)} chunks")
        return chunks
    
    def create_resume_embeddings(self, chunks):
        """Store resume chunks in vector DB"""
        print("Creating resume embeddings...")
        
        # Delete existing collection if it exists
        try:
            self.client.delete_collection("resume")
        except:
            pass
            
        collection = self.client.get_or_create_collection("resume")
        
        for idx, chunk in enumerate(chunks):
            embedding = self.embedding_model.encode(chunk.page_content)
            collection.add(
                embeddings=[embedding.tolist()],
                documents=[chunk.page_content],
                ids=[f"resume_chunk_{idx}"]
            )
        
        print(f"✓ Stored {len(chunks)} resume chunks in database")
        return collection
