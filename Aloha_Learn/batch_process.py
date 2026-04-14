import subprocess
import os
import json
import sys

def build_resume_list(projects_dir):
    records={}
    if os.path.exists('processed_record.json'):
        with open('processed_record.json', 'r') as f:
            records = json.load(f)
    resume_list=[]
    all_projects=[]
    for project in os.listdir(projects_dir):
        if not project.startswith('Quick_Recording'):
            all_projects.append(project)
    resume_list = [project for project in all_projects if project not in records.get('processed_projects', [])]
    return records.get('processed_projects', []), resume_list

def save_records(processed_projects, resume_list):
    records={
        'processed_projects': processed_projects,
        'resume_list': resume_list}
    with open('processed_record.json', 'w') as f:
        json.dump(records, f)

def process(project_name):
    try:
        result=subprocess.run([sys.executable, 'parser.py', project_name], check=True, capture_output=True, text=True)
        if result.returncode == 0:
            return True
    except subprocess.CalledProcessError as e:
        print(f'Error processing {project_name}: {e.stderr}')
        return False
    
if __name__ == "__main__":
    projects_dir = './projects'
    processed_projects, resume_list = build_resume_list(projects_dir)
    print(f'Already processed projects: {len(processed_projects)}')
    print(f'The number of Projects to process: {len(resume_list)}')
    try:
        while resume_list:
            project=resume_list[0]
            print(f'Processing project: {project}')
            success = process(project)
            if success:
                processed_projects.append(project)
                resume_list.pop(0)
        print('All projects processed successfully.')
        save_records(processed_projects, resume_list)
    except KeyboardInterrupt:
        print('Process interrupted. Saving progress...')
        save_records(processed_projects, resume_list)
