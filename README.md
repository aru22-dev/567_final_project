# 🔍 Personalized Tech Recommendations Using Text Mining of Product Reviews

An end-to-end Natural Language Processing (NLP) pipeline that transforms thousands of Amazon laptop reviews into structured, interpretable, and explainable product insights including aspect-based sentiment, summaries, brand detection, and preference aware recommendations.

---

## 🚀 What This Project Does

This system helps users make smarter tech buying decisions by:

• Extracting feature level opinions  
• Classifying sentiment (positive, negative, neutral)  
• Generating automatic pros & cons summaries  
• Detecting brands and product models (NER)  
• Matching natural language user preferences to real review evidence  
• Producing transparent, explainable recommendations  

Unlike star ratings, this system shows WHY a product is recommended.

---

## 🧠 Key Features

• Aspect-Based Sentiment Analysis  
  Battery, Performance, Display, Portability, Build Quality, Price  

• Named Entity Recognition (NER)  
  Extracts brands and model names using spaCy  

• Extractive Summarization  
  Generates readable pros & cons from real reviews  

• Preference-Aware Ranking  
  Matches user queries to aspect sentiment evidence  

• Full Evaluation Pipeline  
  Sentiment (Accuracy, F1)  
  NER (Precision, Recall, F1)  
  Summarization (ROUGE)

---

## 🛠️ Tech Stack

Python  
Pandas, NumPy  
spaCy  
VADER Sentiment  
Scikit-learn  
ROUGE Score  

---

## 📂 Project Structure

567_final_project/

data/  
• raw/ – Raw Amazon review data  
• intermediate/ – Cleaned and processed datasets  
• gold/ – Human-labeled evaluation files  

src/  
• preprocessing.py  
• aspects.py  
• sentiment.py  
• summarization.py  
• ner_module.py  
• recommender.py  
• evaluation.py  

scripts/  
• run_preprocessing.py  
• run_methods.py  
• run_evaluation.py  

README.md  

---

## ▶️ How to Run the Project

1. Create Virtual Environment

python -m venv .venv  
source .venv/bin/activate  

2. Install Dependencies

pip install -r requirements.txt  
python -m spacy download en_core_web_sm  

3. Run Preprocessing

python scripts/run_preprocessing.py  

4. Run NLP Methods

python scripts/run_methods.py  

5. Run Evaluation

python scripts/run_evaluation.py  

---

## 📊 Example Output

• Feature-level sentiment scores  
• Pros & cons summaries  
• Extracted brand & model names  
• Ranked product recommendations  
• Evaluation metrics for all NLP modules  

---

## 🔮 Future Work

• Deploy as a full web-based application (UI + backend)  
• Integrate Reddit data from:
  r/SuggestALaptop  
  r/buildapc  
  r/techsupport  
• Add transformer-based summarization (BART)  
• Use embedding-based recommendation matching  
• Enable real-time product discovery  

---

⭐ If you found this project useful, feel free to star the repo!
