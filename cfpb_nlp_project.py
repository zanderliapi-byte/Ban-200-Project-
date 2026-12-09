# CFPB Complaint Routing - BAN200 Project
# Zander Liapis, Fall 2026

import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings('ignore')

import nltk
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import matplotlib.pyplot as plt
import seaborn as sns

import os
os.makedirs('figures', exist_ok=True)

# load the data
# dataset: https://www.kaggle.com/datasets/selener/consumer-complaint-database
# upload rows.csv to the same folder before running
df = pd.read_csv('rows.csv', low_memory=False)
print(f"loaded {len(df)} records")

# only keep rows that have a complaint narrative
df = df[df['Consumer complaint narrative'].notna()].copy()
print(f"with narratives: {len(df)}")

# map the 18 product categories down to 9
product_map = {
    'Credit reporting, credit repair services, or other personal consumer reports': 'Credit reporting',
    'Credit reporting': 'Credit reporting',
    'Debt collection': 'Debt collection',
    'Mortgage': 'Mortgage',
    'Credit card or prepaid card': 'Credit/prepaid card',
    'Credit card': 'Credit/prepaid card',
    'Prepaid card': 'Credit/prepaid card',
    'Checking or savings account': 'Checking/savings',
    'Bank account or service': 'Checking/savings',
    'Student loan': 'Student loan',
    'Vehicle loan or lease': 'Vehicle loan/lease',
    'Consumer Loan': 'Vehicle loan/lease',
    'Money transfer, virtual currency, or money service': 'Money transfer/service',
    'Money transfers': 'Money transfer/service',
    'Virtual currency': 'Money transfer/service',
    'Payday loan, title loan, or personal loan': 'Payday/personal loan',
    'Payday loan': 'Payday/personal loan',
    'Other financial service': 'Payday/personal loan',
}

df['product'] = df['Product'].map(product_map)
df = df.dropna(subset=['product'])
df = df.drop_duplicates(subset='Consumer complaint narrative')

# remove really short complaints (less than 10 words)
df['word_count'] = df['Consumer complaint narrative'].str.split().str.len()
df = df[df['word_count'] >= 10].copy()
df = df.reset_index(drop=True)
print(f"usable: {len(df)}")
print(df['product'].value_counts())

# take a stratified sample of 200k and split 70/15/15
sample, _ = train_test_split(df, train_size=200000, random_state=42, stratify=df['product'])
train_val, test = train_test_split(sample, test_size=0.15, random_state=42, stratify=sample['product'])
train, val = train_test_split(train_val, test_size=15/85, random_state=42, stratify=train_val['product'])

# make copies so we can add columns without warnings
train = train.copy()
val = val.copy()
test = test.copy()

print(f"train: {len(train)}, val: {len(val)}, test: {len(test)}")

# text cleaning function
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'xxxx+', '', text)          # remove redacted markers
    text = re.sub(r'\{\$[\d,.]+\}', '', text)  # remove dollar amounts
    text = re.sub(r'[^a-z\s]', ' ', text)      # keep only letters
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words and len(t) > 1]
    return ' '.join(tokens)

print("cleaning text...")
train['clean'] = train['Consumer complaint narrative'].apply(clean_text)
val['clean'] = val['Consumer complaint narrative'].apply(clean_text)
test['clean'] = test['Consumer complaint narrative'].apply(clean_text)

# tfidf
tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1,2), min_df=5, max_df=0.95)
X_train = tfidf.fit_transform(train['clean'])
X_val = tfidf.transform(val['clean'])
X_test = tfidf.transform(test['clean'])

y_train = train['product']
y_val = val['product']
y_test = test['product']

# train naive bayes
nb = MultinomialNB(alpha=0.1)
nb.fit(X_train, y_train)
nb_pred = nb.predict(X_val)
nb_acc = accuracy_score(y_val, nb_pred)
nb_f1 = f1_score(y_val, nb_pred, average='macro')
print(f"\nNaive Bayes  -  acc: {nb_acc:.4f}  macro f1: {nb_f1:.4f}")

# train logistic regression with balanced weights
lr = LogisticRegression(max_iter=1000, class_weight='balanced', C=1.0, solver='saga', n_jobs=-1)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_val)
lr_acc = accuracy_score(y_val, lr_pred)
lr_f1 = f1_score(y_val, lr_pred, average='macro')
print(f"Log Reg      -  acc: {lr_acc:.4f}  macro f1: {lr_f1:.4f}")

# train linear svm with calibration so we get probabilities
svm_base = LinearSVC(max_iter=2000, class_weight='balanced', C=1.0, dual='auto')
svm = CalibratedClassifierCV(svm_base, cv=3, method='sigmoid')
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_val)
svm_acc = accuracy_score(y_val, svm_pred)
svm_f1 = f1_score(y_val, svm_pred, average='macro')
print(f"Linear SVM   -  acc: {svm_acc:.4f}  macro f1: {svm_f1:.4f}")

# best model is svm, evaluate on test set
best = svm
test_pred = best.predict(X_test)
test_acc = accuracy_score(y_test, test_pred)
test_f1 = f1_score(y_test, test_pred, average='macro')
print(f"\n--- Test Set ---")
print(f"acc: {test_acc:.4f}  macro f1: {test_f1:.4f}")
print(classification_report(y_test, test_pred))

# confidence routing
test_probs = best.predict_proba(X_test)
max_prob = np.max(test_probs, axis=1)

print("confidence routing results:")
for t in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
    mask = max_prob >= t
    if mask.sum() == 0:
        continue
    acc = accuracy_score(y_test[mask], test_pred[mask])
    cov = mask.sum() / len(y_test)
    print(f"  threshold {t:.2f}  ->  coverage: {cov:.1%}  accuracy: {acc:.4f}")

# --- figures ---

# 1. class distribution
fig, ax = plt.subplots(figsize=(10, 5))
counts = sample['product'].value_counts()
counts.plot.barh(ax=ax, color='steelblue')
ax.set_xlabel('Number of Complaints')
ax.set_title('Class Distribution (200k sample)')
plt.tight_layout()
plt.savefig('figures/class_distribution.png', dpi=150)
plt.show()

# 2. model comparison bar chart
models = ['Naive Bayes', 'Logistic Reg', 'Linear SVM']
accs = [nb_acc, lr_acc, svm_acc]
f1s = [nb_f1, lr_f1, svm_f1]

x = np.arange(len(models))
w = 0.35
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x - w/2, accs, w, label='Accuracy', color='steelblue')
ax.bar(x + w/2, f1s, w, label='Macro F1', color='coral')
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim(0.7, 0.9)
ax.legend()
ax.set_title('Model Comparison (Validation)')
plt.tight_layout()
plt.savefig('figures/model_comparison.png', dpi=150)
plt.show()

# 3. per-class f1 bar chart
report = classification_report(y_test, test_pred, output_dict=True)
classes = sorted([k for k in report if k not in ['accuracy','macro avg','weighted avg']])
f1_vals = [report[c]['f1-score'] for c in classes]

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(classes, f1_vals, color='steelblue')
ax.set_xlabel('F1 Score')
ax.set_title('Per-Class F1 (Test Set, Linear SVM)')
ax.set_xlim(0, 1)
for i, v in enumerate(f1_vals):
    ax.text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig('figures/per_class_f1.png', dpi=150)
plt.show()

# 4. confusion matrix
cm = confusion_matrix(y_test, test_pred, labels=best.classes_)
short_names = {
    'Checking/savings': 'Check/Sav', 'Credit reporting': 'Credit Rep',
    'Credit/prepaid card': 'Card', 'Debt collection': 'Debt Coll',
    'Money transfer/service': 'Money Xfer', 'Mortgage': 'Mortgage',
    'Payday/personal loan': 'Payday/Pers', 'Student loan': 'Student',
    'Vehicle loan/lease': 'Vehicle'
}
labels = [short_names.get(l, l) for l in best.classes_]
cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(cm_pct, annot=True, fmt='.1f', cmap='Blues',
            xticklabels=labels, yticklabels=labels, ax=ax)
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
ax.set_title('Confusion Matrix (% of actual class)')
plt.tight_layout()
plt.savefig('figures/confusion_matrix.png', dpi=150)
plt.show()

# 5. routing curve
thresholds = np.arange(0.30, 1.00, 0.02)
coverages = []
accuracies = []
for t in thresholds:
    mask = max_prob >= t
    if mask.sum() == 0:
        break
    coverages.append(mask.sum() / len(y_test))
    accuracies.append(accuracy_score(y_test[mask], test_pred[mask]))

fig, ax1 = plt.subplots(figsize=(9, 5))
ax1.plot(thresholds[:len(coverages)], accuracies, 'b-o', markersize=3, label='Accuracy')
ax1.set_xlabel('Confidence Threshold')
ax1.set_ylabel('Accuracy', color='b')
ax1.axhline(y=0.90, color='red', linestyle='--', alpha=0.7, label='90% target')
ax1.set_ylim(0.8, 1.0)

ax2 = ax1.twinx()
ax2.plot(thresholds[:len(coverages)], coverages, 'g-s', markersize=3, label='Coverage')
ax2.set_ylabel('Coverage', color='g')
ax2.set_ylim(0, 1)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')
ax1.set_title('Confidence Routing: Accuracy vs Coverage')
plt.tight_layout()
plt.savefig('figures/routing_curve.png', dpi=150)
plt.show()

print("\ndone, figures saved to figures/")
