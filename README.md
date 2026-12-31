# AI Resume & Job Description Matcher (ATS Scorer)

An interactive **NLP & Machine Learning** web application built with **Python, Scikit-Learn, Plotly, and Streamlit**. It calculates the similarity between a candidate's resume and a job description using **TF-IDF vectorization** and **Cosine Similarity**, and highlights matched vs. missing skills.

## Features
- **ATS Match Scoring:** Computes semantic overlap percentage using TF-IDF + Cosine Similarity.
- **Skill Gap Analysis:** Automatically extracts and compares technical and business skills.
- **Visual Breakdown:** Interactive Plotly chart and progress indicators.

## Tech Stack
- Python, Scikit-Learn, Pandas, Plotly, Streamlit

## Run Locally
```bash
git clone [https://github.com/ashutoshkumar91/ai-resume-matcher.git](https://github.com/ashutoshkumar91/ai-resume-matcher.git)
cd ai-resume-matcher
pip install -r requirements.txt
streamlit run app.py
