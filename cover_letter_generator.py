from sentence_transformers import SentenceTransformer
import google.generativeai as genai
import os

class CoverLetterGenerator:
    def __init__(self, resume_collection, api_key):
        self.resume_collection = resume_collection
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Configure Gemini
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-1.5-pro')
    
    def retrieve_relevant_experience(self, job_description):
        """Retrieve relevant parts of resume"""
        print("  → Searching resume for relevant experience...")
        job_embedding = self.embedding_model.encode(job_description)
        
        results = self.resume_collection.query(
            query_embeddings=[job_embedding.tolist()],
            n_results=3
        )
        
        relevant_experience = "\n\n".join(results['documents'][0])
        print("  ✓ Found relevant resume sections")
        return relevant_experience
    
    def generate_cover_letter(self, job_title, company, 
                             job_description, style="professional"):
        """Generate customized cover letter"""
        print(f"\nGenerating cover letter for {job_title} at {company}...")
        
        # Retrieve relevant resume sections
        relevant_exp = self.retrieve_relevant_experience(job_description)
        
        prompt = f"""Write a professional cover letter for this job application:

Position: {job_title}
Company: {company}

Job Requirements:
{job_description}

My Relevant Experience:
{relevant_exp}

Write a 250-300 word cover letter that:
- Opens with enthusiasm
- Highlights specific relevant skills
- Includes concrete examples
- Shows genuine interest in the role
- Ends with a clear call to action"""
        
        print("  → Sending to Gemini...")
        try:
            response = self.model.generate_content(prompt)
            cover_letter = response.text
        except Exception as e:
            print(f"  ❌ Error: {e}")
            cover_letter = "Error generating cover letter"
        
        print("  ✓ Cover letter generated!")
        return cover_letter
    
    def save_cover_letter(self, cover_letter, job_id):
        """Save generated cover letter"""
        os.makedirs("cover_letters", exist_ok=True)
        filename = f"cover_letters/{job_id}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(cover_letter)
        
        return filename
