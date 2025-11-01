from sentence_transformers import SentenceTransformer
import chromadb

class JobMatcher:
    def __init__(self, resume_collection):
        self.resume_collection = resume_collection
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.client = chromadb.PersistentClient(path="./chroma_db")
        self.job_collection = self.client.get_or_create_collection("jobs")
    
    def add_job_posting(self, job_title, job_description, company, url):
        """Add job posting to database"""
        print(f"Adding job: {job_title} at {company}")
        
        job_embedding = self.embedding_model.encode(job_description)
        job_id = f"{company}_{job_title}".replace(" ", "_").replace("/", "_")
        
        # Check if job already exists
        try:
            existing = self.job_collection.get(ids=[job_id])
            if existing['ids']:
                print(f"  Job already exists, updating...")
                self.job_collection.delete(ids=[job_id])
        except:
            pass
        
        self.job_collection.add(
            embeddings=[job_embedding.tolist()],
            documents=[job_description],
            metadatas=[{
                "title": job_title,
                "company": company,
                "url": url,
                "status": "not_applied"
            }],
            ids=[job_id]
        )
        
        print(f"✓ Job added: {job_id}")
        return job_id
    
    def match_jobs(self, top_k=5):
        """Find jobs matching your resume"""
        print(f"\nFinding top {top_k} matching jobs...")
        
        # Get all resume chunks
        resume_results = self.resume_collection.get()
        
        if not resume_results['documents']:
            print("Error: No resume data found!")
            return []
        
        resume_text = " ".join(resume_results['documents'])
        
        # Create query embedding
        query_embedding = self.embedding_model.encode(resume_text)
        
        # Check if there are any jobs
        job_count = self.job_collection.count()
        if job_count == 0:
            print("No jobs found in database")
            return []
        
        # Search for similar jobs
        results = self.job_collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, job_count)
        )
        
        if not results['ids'][0]:
            print("No jobs found in database")
            return []
        
        matched_jobs = []
        for i in range(len(results['ids'][0])):
            matched_jobs.append({
                'job_id': results['ids'][0][i],
                'title': results['metadatas'][0][i]['title'],
                'company': results['metadatas'][0][i]['company'],
                'url': results['metadatas'][0][i]['url'],
                'similarity_score': 1 - results['distances'][0][i],
                'description': results['documents'][0][i]
            })
        
        return matched_jobs
