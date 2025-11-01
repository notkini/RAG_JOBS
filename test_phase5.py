from resume_processor import ResumeProcessor
from job_matcher import JobMatcher
from cover_letter_generator import CoverLetterGenerator
from dotenv import load_dotenv
import os

load_dotenv()

print("=== PHASE 5: Cover Letter Generation Test ===\n")

# Initialize system
print("Step 1: Loading resume...")
resume_path = os.getenv("RESUME_PATH", "data/resume.pdf")
processor = ResumeProcessor(resume_path)
chunks = processor.load_resume()
resume_collection = processor.create_resume_embeddings(chunks)

print("\nStep 2: Creating job matcher...")
matcher = JobMatcher(resume_collection)

print("\nStep 3: Creating cover letter generator...")
api_key = os.getenv("GEMINI_API_KEY")  
if not api_key:
    print("❌ ERROR: GEMINI_API_KEY not found in .env file!")
    print("Please add your Gemini API key to .env")
    print("Get one free at: https://aistudio.google.com/app/apikey")
    exit()

generator = CoverLetterGenerator(resume_collection, api_key)

# Add the Data Analyst job
print("\nStep 4: Adding target job...")
job_title = "Data Analyst Intern"
job_description = """
Looking for a Data Analyst intern with skills in Python, SQL, and Excel.
You will work on data cleaning, analysis, and visualization using Pandas, 
Power BI, and creating dashboards. Must know statistical analysis.
Perfect for recent graduates with strong analytical skills.
"""
company = "TechCorp India"
url = "https://example.com/data-analyst-intern"

job_id = matcher.add_job_posting(
    job_title=job_title,
    job_description=job_description,
    company=company,
    url=url
)

# Generate cover letter
print("\n" + "="*60)
print("Step 5: Generating Cover Letter...")
print("="*60)

cover_letter = generator.generate_cover_letter(
    job_title=job_title,
    company=company,
    job_description=job_description
)

# Save it
print("\nStep 6: Saving cover letter...")
filepath = generator.save_cover_letter(cover_letter, job_id)

# Display results
print("\n" + "="*60)
print("📝 GENERATED COVER LETTER")
print("="*60)
print(f"\nFor: {job_title} at {company}")
print(f"Saved to: {filepath}\n")
print("-"*60)
print(cover_letter)
print("-"*60)

print("\n" + "="*60)
print("✓✓✓ PHASE 5 COMPLETE! ✓✓✓")
print("="*60)
print("\nYour RAG system can now:")
print("✅ Load and vectorize your resume")
print("✅ Match jobs to your skills")
print("✅ Generate personalized cover letters")
print("✅ Retrieve ONLY relevant experience for each job")
print("\nThis is the power of RAG in action! 🚀")
