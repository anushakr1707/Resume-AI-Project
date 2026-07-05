# app.py
import streamlit as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from utils import extract_text_from_pdf, extract_skills, ALL_SKILLS
from predict import predict_job_role, get_missing_skills, ROLE_SKILLS

st.set_page_config(page_title="AI Resume Analyzer", layout="wide", page_icon="📄")

st.markdown("""
<style>
    .main { background-color: #f5f7fa; }
    .stButton>button {
        background-color: #4CAF50; color: white;
        border-radius: 8px; font-size: 16px;
        padding: 10px 24px;
    }
    .title { text-align: center; color: #2c3e50; }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='title'>📄 AI Resume Analyzer & Job Recommender</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:gray;'>Upload your resume to get AI-powered job predictions, skill gap analysis & GenAI suggestions</p>", unsafe_allow_html=True)
st.markdown("---")

# ── Load Hugging Face model ONCE ──────────────────────────────────────────────
@st.cache_resource
def load_genai_model():
    try:
        from transformers import pipeline
        generator = pipeline(
            "text2text-generation",
            model="google/flan-t5-small",
            max_new_tokens=200
        )
        return generator
    except Exception as e:
        return None

with st.spinner("Loading AI model (first time takes 1-2 mins)..."):
    generator = load_genai_model()

if generator:
    st.success("✅ GenAI model loaded!")
else:
    st.warning("⚠️ GenAI model failed to load. Using rule-based suggestions.")

st.markdown("---")

# ── File Upload ───────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader("📂 Upload Your Resume (PDF)", type=["pdf"])

if uploaded_file is not None:
    with st.spinner("Analyzing your resume..."):
        resume_text = extract_text_from_pdf(uploaded_file)

    if not resume_text.strip():
        st.error("Could not extract text from this PDF. Try a different file.")
    else:

        # ── Section 1: Extracted Text + Predicted Role ────────────────────────
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 📝 Extracted Resume Text")
            st.text_area("", resume_text[:1000] + "...", height=200)

        with col2:
            st.markdown("### 🎯 Predicted Job Role")
            role = predict_job_role(resume_text)
            st.success(f"**{role}**")

            required_skills = ROLE_SKILLS.get(role, [])
            found, missing = get_missing_skills(resume_text, required_skills)

            st.markdown("### ✅ Skills Found")
            if found:
                skills_html = " ".join([
                    f"<span style='background:#d4edda;padding:4px 10px;"
                    f"border-radius:20px;margin:3px;display:inline-block;"
                    f"color:#155724;font-size:13px;'>✅ {s}</span>"
                    for s in found
                ])
                st.markdown(skills_html, unsafe_allow_html=True)
            else:
                st.warning("No known skills detected.")

            st.markdown("### ❌ Missing Skills")
            if missing:
                missing_html = " ".join([
                    f"<span style='background:#f8d7da;padding:4px 10px;"
                    f"border-radius:20px;margin:3px;display:inline-block;"
                    f"color:#721c24;font-size:13px;'>❌ {s}</span>"
                    for s in missing
                ])
                st.markdown(missing_html, unsafe_allow_html=True)
            else:
                st.success("You have all key skills for this role!")

        st.markdown("---")

        # ── Section 2: Skill Gap Charts ───────────────────────────────────────
        st.markdown("### 📊 Skill Gap Analysis Chart")

        if required_skills:
            col_chart1, col_chart2 = st.columns(2)

            with col_chart1:
                st.markdown("#### 🥧 Skill Coverage")
                labels = ["Skills You Have", "Skills Missing"]
                sizes = [max(len(found), 1), max(len(missing), 1)]
                colors = ["#28a745", "#dc3545"]

                fig1, ax1 = plt.subplots(figsize=(5, 4))
                ax1.pie(
                    sizes,
                    labels=labels,
                    colors=colors,
                    autopct="%1.1f%%",
                    startangle=90
                )
                ax1.set_title("Skill Coverage")
                plt.tight_layout()
                st.pyplot(fig1)
                plt.close(fig1)

            with col_chart2:
                st.markdown("#### 📊 Skill-by-Skill Breakdown")
                skill_status = [1 if s in found else 0 for s in required_skills]
                bar_colors = ["#28a745" if s == 1 else "#dc3545" for s in skill_status]

                fig2, ax2 = plt.subplots(figsize=(5, 4))
                ax2.barh(required_skills, skill_status, color=bar_colors)
                ax2.set_xlim(0, 1.5)
                ax2.set_xlabel("Have it (1) / Missing (0)")
                ax2.set_title("Skills Breakdown")
                plt.tight_layout()
                st.pyplot(fig2)
                plt.close(fig2)
        else:
            st.info("No required skills mapped for this role yet.")

        st.markdown("---")

        # ── Section 3: Hugging Face GenAI Suggestions ────────────────────────
        st.markdown("### 🤖 GenAI Powered Suggestions (Hugging Face)")

        with st.spinner("Generating AI suggestions..."):
            if generator:
                missing_text = ", ".join(missing) if missing else "none"
                found_text = ", ".join(found) if found else "none"

                prompt = (
                    f"A candidate applying for {role} has these skills: {found_text}. "
                    f"They are missing: {missing_text}. "
                    f"Give 3 specific resume improvement tips."
                )

                try:
                    result = generator(prompt)
                    ai_text = result[0]["generated_text"]
                    st.info(f"🤖 **Hugging Face AI says:**\n\n{ai_text}")

                except Exception as e:
                    st.warning(f"GenAI error: {e}. Using rule-based suggestions.")
                    generator = None

            if not generator:
                if missing:
                    suggestion = f"""
**📌 Role Matched:** {role}

**🔧 Skills to Add:**
{chr(10).join([f'- Learn **{s}** and build a project using it' for s in missing])}

**💡 Resume Tips:**
- Quantify your achievements (e.g. "Improved test coverage by 40%")
- Add GitHub or portfolio links
- Use action verbs: Built, Designed, Automated, Optimized
- Keep resume to 1 page if under 3 years experience
                    """
                else:
                    suggestion = f"""
**📌 Role Matched:** {role}

**✅ Great news!** Your resume covers all key skills for this role.

**💡 Next Steps:**
- Apply to companies hiring {role}s
- Prepare for technical interviews
- Add measurable achievements to each bullet point
                    """
                st.markdown(suggestion)

        st.markdown("---")

        # ── Section 4: Learning Roadmap ───────────────────────────────────────
        st.markdown("### 🗺️ Personalized Learning Roadmap")

        if missing:
            for i, skill in enumerate(missing[:5], 1):
                st.markdown(
                    f"**Week {i*2-1}-{i*2}:** "
                    f"Learn `{skill}` → Build a mini project → Add to resume ✅"
                )
        else:
            st.success("🎉 Focus on interview preparation and quantifying achievements!")

        st.markdown("---")

        # ── Section 5: Download Report ────────────────────────────────────────
        st.markdown("### 📥 Download Your Report")

        report = f"""
AI RESUME ANALYZER REPORT
==========================
Predicted Job Role : {role}
Skills Found       : {', '.join(found) if found else 'None'}
Missing Skills     : {', '.join(missing) if missing else 'None'}

AI SUGGESTIONS
==============
{'Add missing skills: ' + ', '.join(missing) if missing else 'Your resume looks great!'}

LEARNING ROADMAP
================
{chr(10).join([f'Week {i*2-1}-{i*2}: Learn {s}' for i, s in enumerate(missing[:5], 1)]) if missing else 'Prepare for interviews!'}

GENERAL TIPS
============
- Add GitHub links to resume
- Quantify your achievements with numbers
- Keep resume clean and ATS-friendly
- Use action verbs in every bullet point
        """

        st.download_button(
            label="📄 Download Report as TXT",
            data=report,
            file_name="resume_analysis_report.txt",
            mime="text/plain"
        )