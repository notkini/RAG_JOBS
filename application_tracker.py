import pandas as pd
from datetime import datetime
import os

class ApplicationTracker:
    def __init__(self, db_path="data/applications.csv"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.load_database()
    
    def load_database(self):
        """Load or create tracking database"""
        try:
            self.df = pd.read_csv(self.db_path)
            print(f"Loaded {len(self.df)} existing applications")
        except FileNotFoundError:
            self.df = pd.DataFrame(columns=[
                'job_id', 'company', 'title', 'applied_date',
                'status', 'url', 'notes', 'cover_letter_path'
            ])
            print("Created new application tracking database")
    
    def add_application(self, job_id, company, title, url, 
                       cover_letter_path=None, notes=""):
        """Record new application"""
        # Check if already applied
        if job_id in self.df['job_id'].values:
            print(f"  Already applied to this job. Updating record.")
            self.update_status(job_id, 'applied', notes)
            return
        
        new_row = {
            'job_id': job_id,
            'company': company,
            'title': title,
            'applied_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'status': 'applied',
            'url': url,
            'notes': notes,
            'cover_letter_path': cover_letter_path
        }
        
        self.df = pd.concat([self.df, pd.DataFrame([new_row])], 
                           ignore_index=True)
        self.df.to_csv(self.db_path, index=False)
        print(f"✓ Application tracked in database")
    
    def update_status(self, job_id, status, notes=""):
        """Update application status"""
        self.df.loc[self.df['job_id'] == job_id, 'status'] = status
        if notes:
            current_notes = self.df.loc[self.df['job_id'] == job_id, 'notes'].values[0]
            if pd.isna(current_notes):
                current_notes = ""
            new_notes = f"{current_notes}\n{datetime.now().strftime('%Y-%m-%d')}: {notes}"
            self.df.loc[self.df['job_id'] == job_id, 'notes'] = new_notes
        
        self.df.to_csv(self.db_path, index=False)
        print(f"✓ Status updated to: {status}")
    
    def get_statistics(self):
        """Get application statistics"""
        if len(self.df) == 0:
            return {
                'total_applications': 0,
                'by_status': {},
                'recent_applications': []
            }
        
        stats = {
            'total_applications': len(self.df),
            'by_status': self.df['status'].value_counts().to_dict(),
            'recent_applications': self.df.tail(5).to_dict('records')
        }
        return stats
