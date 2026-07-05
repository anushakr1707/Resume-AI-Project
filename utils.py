# utils.py
import re
import string
import PyPDF2

def clean_text(text):
    """Lowercase, remove punctuation, remove extra spaces."""
    text = text.lower()
    text = re.sub(r'\d+', '', text)  # remove numbers
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_text_from_pdf(pdf_file):
    """Extract raw text from an uploaded PDF resume."""
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def extract_skills(text, skill_list):
    """Check which known skills appear in the resume text."""
    text = text.lower()
    found_skills = [skill for skill in skill_list if skill.lower() in text]
    return found_skills

# A basic master skill list — expand this as you like
ALL_SKILLS = [
    "Python", "Java", "SQL", "HTML", "CSS", "JavaScript", "React", "Node.js",
    "MongoDB", "Express", "Pandas", "NumPy", "Scikit-learn", "TensorFlow",
    "Keras", "PyTorch", "AWS", "Azure", "Docker", "Kubernetes", "Jenkins",
    "Git", "Linux", "Excel", "Power BI", "Tableau", "Django", "Flask",
    "Spring Boot", "Hibernate", "REST API", "Selenium", "C++", "Kotlin",
    "Android", "Terraform", "Ansible", "NLP", "Hugging Face", "Transformers"
]