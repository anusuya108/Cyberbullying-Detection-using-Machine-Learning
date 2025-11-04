# Cyberbullying Detection using Machine Learning

# Overview
This project builds an automated text-classification system that detects cyberbullying in social media comments/posts. The system preprocesses raw text, extracts features using TF-IDF, and trains robust classifiers (Logistic Regression and XGBoost). A small interactive dashboard (Streamlit / Power BI) visualizes dataset statistics, model metrics, and allows live text prediction for demo.

# Problem Statement
Online harassment and cyberbullying are serious problems that impact user safety and well-being. Quickly and accurately flagging abusive content supports moderation, protects users, and helps platforms enforce community guidelines.

# Objectives
Build a reliable text classifier to detect cyberbullying vs non-cyberbullying content.

Perform rigorous preprocessing and feature engineering for text data.

Evaluate models using precision, recall, F1-score, and ROC-AUC to manage false positives/negatives.

Provide an interactive demo (Streamlit) and a simple dashboard (Power BI) to present results and allow live testing.

# Dataset
Use a labeled dataset of social media comments or tweets with classes like abusive, cyberbullying, hate, non-abusive.
Public sources: Kaggle (search “cyberbullying”, “hate speech”, “twitter harassment”), or create a labeled sample.
Place the dataset as CSV: data/cyberbullying.csv with at least columns: id, text, label.

 # Workflow

Data ingestion → exploratory data analysis (class balance, word clouds, length distribution).

Text preprocessing: lowercasing, remove URLs/mentions/HTML, remove punctuation, tokenization, stopword removal, optional lemmatization.

Feature extraction: TF-IDF (unigrams + bigrams), optionally word embeddings or pretrained transformers for advanced results.

Model training: Logistic Regression (baseline), XGBoost (strong tabular baseline), optionally fine-tune BERT (advanced).

Evaluation: confusion matrix, classification report, ROC-AUC, precision-recall for imbalanced data.

Deployment: Save model + vectorizer; build Streamlit app for demo; create Power BI dashboard for metrics and dataset insights.

# Key Results 

Logistic Regression: F1-score 0.86 (balanced dataset, after class-weight tuning).

XGBoost: slight improvement in recall for bullying class.

Reduced false negatives through threshold tuning and class-weighting.

# Tools & Technologies

Python, Jupyter Notebook

pandas, NumPy, scikit-learn, XGBoost, NLTK / spaCy

Matplotlib, Seaborn, wordcloud

Streamlit (demo), Power BI (dashboard)

Git & GitHub

# Ethical Considerations

Bias & fairness: evaluate across demographic groups if metadata exists.

False positives impact freedom of expression; false negatives impact user safety. Tune thresholds with stakeholders and enable human review.

Privacy: remove personally identifiable information (PII) and follow dataset licensing.

# Future Work

Fine-tune transformer-based models (BERT, RoBERTa) for improved detection.

Multi-label classification (bullying type: harassment, threats, hate).

Real-time pipeline and model monitoring.
