from resume_processor import ResumeProcessor
from job_matcher import JobMatcher
from dotenv import load_dotenv
import os

load_dotenv()

print("=== PHASE 4: Job Matching Test ===\n")

# Initialize resume processor
print("Step 1: Loading and processing resume...")
resume_path = os.getenv("RESUME_PATH", "data/resume.pdf")
processor = ResumeProcessor(resume_path)
chunks = processor.load_resume()
resume_collection = processor.create_resume_embeddings(chunks)

print("\nStep 2: Creating job matcher...")
matcher = JobMatcher(resume_collection)

# Add sample job postings
print("\nStep 3: Adding job postings...\n")
print("="*60)

matcher.add_job_posting(
    job_title="Data Analyst Intern",
    job_description="""
    Looking for a Data Analyst intern with skills in Python, SQL, and Excel.
    You will work on data cleaning, analysis, and visualization using Pandas, 
    Power BI, and creating dashboards. Must know statistical analysis.
    """,
    company="TechCorp India",
    url="https://example.com/job1"
)

matcher.add_job_posting(
    job_title="Machine Learning Engineer",
    job_description="""
    Seeking ML Engineer with experience in deep learning, neural networks,
    TensorFlow, PyTorch. Build production ML models and deploy them at scale.
    5+ years experience required.
    """,
    company="AI Solutions Ltd",
    url="https://example.com/job2"
)

matcher.add_job_posting(
    job_title="Python Developer",
    job_description="""
    Python developer needed for backend web development. Experience with Django,
    Flask, REST APIs, databases. Build scalable web applications.
    """,
    company="WebDev Co",
    url="https://example.com/job3"
)

matcher.add_job_posting(
    job_title="Business Analyst",
    job_description="""
    Business Analyst role focused on market research, Excel modeling,
    creating presentations, and client communication. MBA preferred.
    """,
    company="Consulting Firm",
    url="https://example.com/job4"
)

# Find matching jobs
print("\n" + "="*60)
print("Step 4: Finding jobs that match your resume...")
print("="*60)

matches = matcher.match_jobs(top_k=4)

print("\n" + "="*60)
print("🎯 JOB MATCH RESULTS (Ranked by Relevance)")
print("="*60)

for i, match in enumerate(matches, 1):
    print(f"\n{'#'*60}")
    print(f"Rank #{i}")
    print(f"{'#'*60}")
    print(f"Position: {match['title']}")
    print(f"Company: {match['company']}")
    print(f"Match Score: {match['similarity_score']:.1%}")
    print(f"URL: {match['url']}")
    print(f"Job ID: {match['job_id']}")
    
    # Rating
    score = match['similarity_score']
    if score > 0.4:
        print("⭐⭐⭐ EXCELLENT MATCH - Apply immediately!")
    elif score > 0.2:
        print("⭐⭐ GOOD MATCH - Strong candidate")
    elif score > 0:
        print("⭐ MODERATE MATCH - Consider applying")
    else:
        print("⚠ WEAK MATCH - May not be ideal fit")

print("\n" + "="*60)
print("✓✓✓ PHASE 4 COMPLETE! ✓✓✓")
print("="*60)
print("\nJob matching is working!")
print("The system can now rank jobs by how well they fit your resume.")
