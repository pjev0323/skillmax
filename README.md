# SkillMax AI: Automated IT Job Classification & Skill Extraction Platform

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://skillmax.streamlit.app)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML-LinearSVC%20%7C%20TF--IDF-8B5CF6?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Deployment](https://img.shields.io/badge/Deployment-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://skillmax.streamlit.app)

**Live Application:** [https://skillmax.streamlit.app](https://skillmax.streamlit.app)

---

## Executive Summary

**SkillMax AI** is an end-to-end Natural Language Processing (NLP) and Machine Learning web application engineered to evaluate unstructured IT job descriptions in real time. Built as a Data Science capstone initiative, the system classifies raw job postings across **25 distinct Information Technology career tracks** and extracts relevant technical stack tokens to support recruitment analytics, curriculum alignment, and candidate skill mapping.

---

## Core Capabilities

* **Multi-Class Role Classification:** Evaluates unstructured text using a trained **Linear Support Vector Classifier (LinearSVC)** to predict the primary IT job category alongside the top 5 candidate roles.
* **Automated Technical Skill Extraction:** Parses normalized text against a custom **TF-IDF n-gram vocabulary index** (unigrams and bigrams) to isolate key programming languages, frameworks, and tools.
* **Probabilistic Confidence Analytics:** Translates raw linear decision function outputs into calibrated softmax fit percentages, rendered through interactive **Plotly** visualizations.
* **NLP Pipeline Transparency:** Includes a dedicated debug view exposing raw input alongside HTML-stripped, lowercased, and stopword-filtered token streams.
* **Standardized Reporting & Sample Presets:** Provides pre-configured industry job samples for rapid benchmarking and generates downloadable `.txt` diagnostic reports.
* **Cross-Platform Responsive Interface:** Engineered with custom CSS3 media queries and glassmorphism styling for consistent usability across desktop and mobile browsers.

---

## System Architecture & Tech Stack

| Layer | Technologies Used |
| :--- | :--- |
| **Application Framework** | Streamlit (`>= 1.39`), Custom CSS3, HTML5 Canvas |
| **Machine Learning Engine** | Scikit-Learn (`LinearSVC`), Joblib Serialization |
| **NLP & Feature Engineering** | TF-IDF Vectorizer (Unigrams & Bigrams), NLTK Stopwords, Regular Expressions |
| **Analytics & Visualization** | Plotly Graph Objects, NumPy |

---

## Repository Structure

```text
skillmax/
├── .devcontainer/              # Development container specifications
├── .vscode/                    # Editor configuration and workspace settings
├── assets/                     # Static UI resources and visual media
├── data/                       # Raw and processed job description datasets
├── models/
│   ├── skillmax_model.pkl      # Serialized LinearSVC classification model
│   └── tfidf_vectorizer.pkl    # Fitted TF-IDF feature vectorizer
├── notebooks/                  # Jupyter notebooks for EDA, preprocessing, and model training
├── app.py                      # Production Streamlit application entry point
├── requirements.txt            # Python environment dependencies
└── README.md                   # Project documentation
```

---

## Local Deployment Guide

Follow these steps to run the application locally:

1. **Clone the Repository**
   ```bash
   git clone https://github.com/pjev0323/skillmax.git
   cd skillmax
   ```

2. **Initialize a Virtual Environment**
   ```bash
   python -m venv env
   # Windows
   env\Scripts\activate
   # macOS / Linux
   source env/bin/activate
   ```

3. **Install Required Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Application**
   ```bash
   streamlit run app.py
   ```

---

## Academic & Development Credits

* **Initiative:** Data Science Project 2026
* **Development Team:** Group DATA-MAX
* **Academic Institution:** College of Information Technology — University of Negros Occidental - Recoletos (UNO-R)