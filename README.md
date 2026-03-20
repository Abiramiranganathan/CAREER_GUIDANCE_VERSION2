# Career Guidance System — Streamlit App

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place all data files in the same folder as app.py
```
streamlit_app/
├── app.py
├── requirements.txt
├── skill_vectors.pkl
├── skill_ranking.csv
├── job_roles_cleaned.csv
├── canonical_map.csv
├── unified_courses.csv
├── category_skills.csv
├── qa_faiss.index
└── qa_data.pkl
```

### 3. Add your Groq API key
Open app.py and update line 28:
```python
GROQ_API_KEY = "your_api_key_here" # Do not put your real key here if pushing to GitHub!
```
Get a free key at: https://console.groq.com

### 4. Run the app
```bash
streamlit run app.py
```

The app opens at http://localhost:8501

---

## How to use

**Tab 1 — My Skills:**
- Type your current skills comma-separated
- Select your target career from the dropdown
- Click "Analyse my skills"

**Tab 2 — Skill Gap Report:**
- See your readiness score before and after learning
- View matched skills (green) and missing skills (red) ranked by importance

**Tab 3 — Learning Plan:**
- Set your daily study hours and target days
- Get course recommendations for each missing skill
- See exact finish dates and time-fit status

**Sidebar — Career Q&A:**
- Ask any career question
- Answers from dataset (fast) or Groq AI (for unknown questions)
- Optional role filter to narrow answers

---

## Files produced by pipeline
| File | Step | Description |
|---|---|---|
| skill_vectors.pkl | Step 1b | MiniLM embeddings for 5082 skills |
| skill_ranking.csv | Step 3 | Composite ranking score per skill |
| job_roles_cleaned.csv | Step 1d | 384 job roles with required skills |
| canonical_map.csv | Step 1b | Alias → canonical skill mapping |
| unified_courses.csv | Step 1a | 4137 Coursera + edX courses |
| category_skills.csv | Step 4 | Required skills per career category |
| qa_faiss.index | Step 6 | FAISS index for Q&A retrieval |
| qa_data.pkl | Step 6 | Q&A dataset for runtime lookup |
