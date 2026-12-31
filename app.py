import streamlit as st
import pandas as pd
import plotly.express as px
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Resume & JD Matcher", layout="wide")

st.title("📄 AI Resume & Job Description Matcher (ATS Scorer)")
st. markdown(
    "An **NLP-powered tool** that measures how closely a resume matches a job description "
    "using **TF-IDF vectorization**, **Cosine Similarity**, and automated **Skill Gap Analysis**."
)

# Predefined skill dictionary for extraction
SKILL_LIST = [
    "python", "sql", "excel", "power bi", "tableau", "machine learning",
    "deep learning", "nlp", "scikit-learn", "tensorflow", "pytorch",
    "pandas", "numpy", "data analysis", "statistics", "communication",
    "project management", "product management", "agile", "scrum", "git",
    "github", "streamlit", "flask", "fastapi", "aws", "azure", "docker",
    "java", "selenium", "testing", "qa", "automation", "marketing", "finance"
]

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\+\#]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def extract_skills(text):
    cleaned = clean_text(text)
    found = [skill for skill in SKILL_LIST if re.search(r"\b" + re.escape(skill) + r"\b", cleaned)]
    return sorted(list(set(found)))

def calculate_similarity(resume_text, jd_text):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform([clean_text(resume_text), clean_text(jd_text)])
    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(score * 100, 1)

# Layout with two input boxes
col1, col2 = st.columns(2)
with col1:
    resume_input = st.text_area(
        "Paste Resume Text",
        height=240,
        placeholder="e.g., MBA graduate skilled in Python, SQL, Power BI, Excel, Scikit-Learn, NLP, and Product Management..."
    )
with col2:
    jd_input = st.text_area(
        "Paste Job Description",
        height=240,
        placeholder="e.g., Looking for an AI/ML analyst with experience in Python, SQL, Machine Learning, NLP, Streamlit, and Git..."
    )

if st.button("Analyze Match Score", type="primary"):
    if resume_input.strip() and jd_input.strip():
        score = calculate_similarity(resume_input, jd_input)
        resume_skills = extract_skills(resume_input)
        jd_skills = extract_skills(jd_input)

        matched = sorted(list(set(resume_skills) & set(jd_skills)))
        missing = sorted(list(set(jd_skills) - set(resume_skills)))

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Overall ATS Match Score", f"{score}%")
        m2.metric("Matched Skills", len(matched))
        m3.metric("Missing Skills", len(missing))

        # Progress bar visual
        st.progress(min(int(score), 100))
        if score >= 70:
            st.success("Strong Match! Your resume aligns well with this role.")
        elif score >= 45:
            st.warning("Moderate Match. Adding the missing keywords below could improve your score.")
        else:
            st.error("Low Match. Consider tailoring your resume toward the job description.")

        # Skill breakdown
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("✅ Matched Skills")
            if matched:
                st.write(", ".join(f"`{s}`" for s in matched))
            else:
                st.write("No exact skills matched from the built-in list.")

        with c2:
            st.subheader("⚠️ Missing Skills (To Add)")
            if missing:
                st.write(", ".join(f"`{s}`" for s in missing))
            else:
                st.write("Great! No missing skills detected.")

        # Chart
        chart_df = pd.DataFrame({
            "Status": ["Matched Skills", "Missing Skills"],
            "Count": [len(matched), len(missing)]
        })
        fig = px.bar(chart_df, x="Status", y="Count", color="Status", title="Skill Gap Overview", text_auto=True)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Please paste both a Resume and a Job Description to analyze.")
