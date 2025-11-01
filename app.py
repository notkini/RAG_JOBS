from flask import Flask, render_template, request, jsonify
from main import JobApplicationRAG
from dotenv import load_dotenv
import os
import json

load_dotenv()

app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False

# Initialize RAG system
rag_system = JobApplicationRAG(
    resume_path=os.getenv("RESUME_PATH", "data/resume.pdf"),
    gemini_api_key=os.getenv("GEMINI_API_KEY")
)

# Store jobs in memory for this session
jobs_data = {}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/add-job', methods=['POST'])
def add_job():
    data = request.json
    try:
        job_id = rag_system.add_job(
            title=data['title'],
            description=data['description'],
            company=data['company'],
            url=data['url']
        )
        jobs_data[job_id] = data
        return jsonify({'success': True, 'job_id': job_id, 'message': 'Job added successfully'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400

@app.route('/api/find-matches', methods=['GET'])
def find_matches():
    try:
        top_k = request.args.get('top_k', 5, type=int)
        matches = rag_system.find_matching_jobs(top_k)
        return jsonify({'success': True, 'matches': matches})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400

@app.route('/api/apply', methods=['POST'])
def apply_to_job():
    data = request.json
    try:
        result = rag_system.apply_to_job(
            job_id=data['job_id'],
            title=data['title'],
            company=data['company'],
            description=data['description'],
            url=data['url'],
            use_cover_letter=data.get('use_cover_letter', False)
        )
        return jsonify({'success': True, 'result': result, 'message': 'Application tracked'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400

@app.route('/api/update-status', methods=['POST'])
def update_status():
    data = request.json
    try:
        rag_system.update_application_status(
            job_id=data['job_id'],
            status=data['status'],
            notes=data.get('notes', '')
        )
        return jsonify({'success': True, 'message': 'Status updated'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400

@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    try:
        stats = rag_system.view_applications()
        return jsonify({'success': True, 'stats': stats})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400

if __name__ == '__main__':
    print("Starting Job Application Tracker RAG Web Server...")
    print("Open http://localhost:5000 in your browser")
    app.run(debug=True, port=5000)
