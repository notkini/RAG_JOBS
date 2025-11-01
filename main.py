from resume_processor import ResumeProcessor
from job_matcher import JobMatcher
from application_tracker import ApplicationTracker
from cover_letter_generator import CoverLetterGenerator
from dotenv import load_dotenv
import os

load_dotenv()

class JobApplicationRAG:
    def __init__(self, resume_path, gemini_api_key=None):
        print("=== Initializing Job Application RAG System ===\n")
        
        # Initialize resume processor
        print("Loading resume...")
        resume_processor = ResumeProcessor(resume_path)
        chunks = resume_processor.load_resume()
        self.resume_collection = resume_processor.create_resume_embeddings(chunks)
        
        # Initialize components
        print("Initializing job matcher...")
        self.job_matcher = JobMatcher(self.resume_collection)
        
        print("Initializing tracker...")
        self.tracker = ApplicationTracker()
        
        # Initialize cover letter generator if API key provided
        self.cover_letter_gen = None
        if gemini_api_key:
            print("Initializing cover letter generator...")
            self.cover_letter_gen = CoverLetterGenerator(
                self.resume_collection, 
                gemini_api_key
            )
        
        print("\n✓ System initialized successfully!\n")
    
    def add_job(self, title, description, company, url):
        """Add new job posting"""
        return self.job_matcher.add_job_posting(
            title, description, company, url
        )
    
    def find_matching_jobs(self, top_k=5):
        """Find jobs that match your skills"""
        matches = self.job_matcher.match_jobs(top_k)
        return matches
    
    def apply_to_job(self, job_id, title, company, description, url, use_cover_letter=False):
        """Apply to a job and optionally generate cover letter"""
        print(f"\n{'='*60}")
        print(f"Applying to: {title} at {company}")
        print(f"{'='*60}\n")
        
        cl_path = None
        cover_letter = None
        
        # Generate cover letter if enabled and generator available
        if use_cover_letter and self.cover_letter_gen:
            try:
                print("Generating cover letter...")
                cover_letter = self.cover_letter_gen.generate_cover_letter(
                    title, company, description
                )
                cl_path = self.cover_letter_gen.save_cover_letter(
                    cover_letter, job_id
                )
                print(f"✓ Cover letter saved to: {cl_path}")
            except Exception as e:
                print(f"⚠ Could not generate cover letter: {e}")
        
        # Track application
        self.tracker.add_application(
            job_id, company, title, url, cl_path
        )
        
        return {
            'job_id': job_id,
            'cover_letter': cover_letter,
            'cover_letter_path': cl_path
        }
    
    def update_application_status(self, job_id, status, notes=""):
        """Update application status"""
        self.tracker.update_status(job_id, status, notes)
    
    def view_applications(self):
        """View all applications"""
        stats = self.tracker.get_statistics()
        return stats
    
    def display_matches(self, matches):
        """Display job matches in formatted way"""
        if not matches:
            print("No matches found.")
            return
        
        print(f"\n{'='*60}")
        print(f"🎯 TOP {len(matches)} MATCHING JOBS")
        print(f"{'='*60}\n")
        
        for i, job in enumerate(matches, 1):
            print(f"{i}. {job['title']} at {job['company']}")
            print(f"   Match Score: {job['similarity_score']:.1%}")
            print(f"   URL: {job['url']}")
            print(f"   Job ID: {job['job_id']}\n")
    
    def display_statistics(self):
        """Display application statistics"""
        stats = self.view_applications()
        
        print(f"\n{'='*60}")
        print("📊 APPLICATION STATISTICS")
        print(f"{'='*60}\n")
        print(f"Total Applications: {stats['total_applications']}")
        
        if stats['by_status']:
            print(f"\nBy Status:")
            for status, count in stats['by_status'].items():
                print(f"  • {status}: {count}")
        
        if stats['recent_applications']:
            print(f"\nRecent Applications:")
            for app in stats['recent_applications']:
                print(f"  • {app['title']} at {app['company']} ({app['status']})")
        
        print(f"{'='*60}\n")

def main():
    # Initialize system
    rag_system = JobApplicationRAG(
        resume_path=os.getenv("RESUME_PATH", "data/resume.pdf"),
        gemini_api_key=os.getenv("GEMINI_API_KEY")
    )
    
    # Example workflow
    print("\n" + "="*60)
    print("DEMO: Adding jobs and finding matches")
    print("="*60 + "\n")
    
    # Add sample jobs
    rag_system.add_job(
        title="Data Analyst Intern",
        description="Looking for a Data Analyst intern with Python, SQL, Excel skills. Work on data cleaning and visualization.",
        company="TechCorp India",
        url="https://example.com/job1"
    )
    
    rag_system.add_job(
        title="Python Developer",
        description="Python developer for backend web development with Django and REST APIs.",
        company="WebDev Co",
        url="https://example.com/job2"
    )
    
    # Find matches
    matches = rag_system.find_matching_jobs(top_k=2)
    rag_system.display_matches(matches)
    
    # Apply to best match
    if matches:
        best_match = matches[0]
        result = rag_system.apply_to_job(
            job_id=best_match['job_id'],
            title=best_match['title'],
            company=best_match['company'],
            description=best_match['description'],
            url=best_match['url'],
            use_cover_letter=False  # Set to True if you have Gemini API key
        )
    
    # View statistics
    rag_system.display_statistics()

if __name__ == "__main__":
    main()
