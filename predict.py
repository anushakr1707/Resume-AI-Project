# predict.py
import pickle
from utils import clean_text, extract_skills, ALL_SKILLS

with open("models/trained_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

def predict_job_role(resume_text):
    cleaned = clean_text(resume_text)
    vector = tfidf.transform([cleaned])
    prediction = model.predict(vector)[0]
    return prediction

def get_missing_skills(resume_text, required_skills):
    found = extract_skills(resume_text, ALL_SKILLS)
    missing = [s for s in required_skills if s not in found]
    return found, missing

ROLE_SKILLS = {
    "Data Science": ["Python", "Pandas", "NumPy", "Scikit-learn", "SQL", "TensorFlow"],
    "Python Developer": ["Python", "Django", "Flask", "REST API", "Git", "SQL"],
    "Java Developer": ["Java", "Spring Boot", "SQL", "Hibernate", "REST API", "Git"],
    "Web Designing": ["HTML", "CSS", "JavaScript", "React", "Git", "Figma"],
    "DevOps Engineer": ["AWS", "Docker", "Kubernetes", "Jenkins", "Linux", "Git"],
    "Database": ["SQL", "MySQL", "PostgreSQL", "MongoDB", "Oracle", "ETL"],
    "Testing": ["Selenium", "Python", "Java", "TestNG", "Automation", "QA"],
    "HR": ["Communication", "Recruitment", "Excel", "HRMS", "Payroll"],
    "Business Analyst": ["SQL", "Excel", "Power BI", "Tableau", "Requirements"],
    "Blockchain": ["Solidity", "Ethereum", "Smart Contracts", "Python", "Web3"],
    "Network Security": ["Firewall", "Linux", "Python", "Cybersecurity", "Networking"],
    "Mechanical Engineer": ["AutoCAD", "SolidWorks", "MATLAB", "Manufacturing"],
    "Civil Engineer": ["AutoCAD", "STAAD Pro", "Construction", "Project Management"],
    "Electrical Engineering": ["MATLAB", "Circuit Design", "AutoCAD", "PLC"],
    "Sales": ["CRM", "Communication", "Excel", "Negotiation", "Salesforce"],
}

if __name__ == "__main__":
    sample = "Python Machine Learning Pandas SQL TensorFlow Data Analysis"
    role = predict_job_role(sample)
    required = ROLE_SKILLS.get(role, [])
    found, missing = get_missing_skills(sample, required)
    print("Predicted Role:", role)
    print("Found Skills:", found)
    print("Missing Skills:", missing)