# CFPB Complaint Routing — BAN200 Final Project

**Zander Liapis | Fall 2026**

NLP pipeline that classifies CFPB consumer complaints by product category using TF-IDF and linear classifiers. Best model: Calibrated Linear SVM (84.1% accuracy, 0.774 macro F1). Includes confidence-based routing that auto-routes 81.8% of complaints at 90.7% accuracy.

## Dataset

Download `rows.csv` from [Kaggle](https://www.kaggle.com/datasets/selener/consumer-complaint-database) and place it in the same directory before running.

## Files

- `cfpb_nlp_project.py` — main project code
- `cfpb_nlp_project.ipynb` — Jupyter notebook version use cfpb_nlp_project.ipynb (1) if your computer is slow 
- `figures/` — output visualizations
