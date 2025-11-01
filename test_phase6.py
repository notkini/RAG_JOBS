from job_matcher import JobMatcher
from resume_processor import ResumeProcessor
from application_tracker import ApplicationTracker
from dotenv import load_dotenv
import os

load_dotenv()

print("=== PHASE 6: Application Tracking Test ===\n")

# Initialize system
print("Step 1: Loading resume and matcher...")
resume_path = os.getenv("RESUME_PATH", "data/resume.pdf")
processor = ResumeProcessor(resume_path)
chunks = processor.load_resume()
resume_collection = processor.create_resume_embeddings(chunks)
matcher = JobMatcher(resume_collection)

print("\nStep 2: Creating tracker...")
tracker = ApplicationTracker()

print("\nStep 3: Adding sample jobs...")
print("="*60)

# Add multiple jobs
jobs = [
    {
        "title": "Data Analyst Intern",
        "company": "TechCorp India",
        "description": "Looking for a Data Analyst intern with Python, SQL, Excel skills.",
        "url": "https://example.com/job1"
    },
    {
        "title": "Python Developer",
        "company": "WebDev Co",
        "description": "Python developer for backend web development.",
        "url": "https://example.com/job2"
    },
    {
        "title": "ML Engineer",
        "company": "AI Labs",
        "description": "Machine learning engineer with deep learning experience.",
        "url": "https://example.com/job3"
    }
]

for job in jobs:
    matcher.add_job_posting(
        job_title=job["title"],
        job_description=job["description"],
        company=job["company"],
        url=job["url"]
    )

print("\n" + "="*60)
print("Step 4: Applying to jobs and tracking...")
print("="*60)

# Apply to all jobs
for job in jobs:
    job_id = f"{job['company']}_{job['title']}".replace(" ", "_").replace("/", "_")
    
    tracker.add_application(
        job_id=job_id,
        company=job["company"],
        title=job["title"],
        url=job["url"],
        notes=f"Applied via automated system"
    )

print("\n" + "="*60)
print("Step 5: Simulating interview process...")
print("="*60)

# Update status for first job
job_id_1 = "TechCorp_India_Data_Analyst_Intern"
print(f"\nReceived interview call from TechCorp India!")
tracker.update_status(job_id_1, "interviewing", "Phone screen scheduled for Monday 2PM")

# Reject for second job
job_id_2 = "WebDev_Co_Python_Developer"
print(f"\nRejection from WebDev Co")
tracker.update_status(job_id_2, "rejected", "They selected another candidate")

print("\n" + "="*60)
print("Step 6: Viewing Statistics...")
print("="*60)

stats = tracker.get_statistics()

print(f"\n📊 APPLICATION STATISTICS")
print(f"{'='*60}")
print(f"Total Applications: {stats['total_applications']}")
print(f"\nStatus Breakdown:")
for status, count in stats['by_status'].items():
    print(f"  • {status}: {count}")

print(f"\n📋 Recent Applications:")
for app in stats['recent_applications']:
    print(f"\n  • {app['title']} at {app['company']}")
    print(f"    Status: {app['status']}")
    print(f"    Date: {app['applied_date']}")
    if app['notes']:
        print(f"    Notes: {app['notes']}")

print("\n" + "="*60)
print("Step 7: Viewing Database File...")
print("="*60)

print("\n✓ Application data saved to: data/applications.csv")
print("\nDatabase contents:")

import pandas as pd
df = pd.read_csv("data/applications.csv")
print(df.to_string())

print("\n" + "="*60)
print("✓✓✓ PHASE 6 COMPLETE! ✓✓✓")
print("="*60)
print("\nYour RAG system can now:")
print("✅ Load and vectorize your resume")
print("✅ Match jobs to your skills")
print("✅ Track applications in a database")
print("✅ Update application statuses")
print("✅ View statistics and history")
print("\n🎉 YOU HAVE A WORKING JOB APPLICATION TRACKER RAG!")
