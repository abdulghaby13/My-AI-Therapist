# 📦 Basic data handling and visualization
import pandas as pd                       # For dataframes and CSV reading
import numpy as np                        # Numerical operations
import re                                 # Regular expressions for text cleaning
import matplotlib.pyplot as plt           # Plotting
import seaborn as sns                     # Enhanced visualizations

# ⚙ Machine Learning tools
from sklearn.feature_extraction.text import TfidfVectorizer   # Convert text to feature vectors
from sklearn.model_selection import train_test_split, GridSearchCV  # Split data & hyperparameter tuning
from sklearn.svm import LinearSVC                    # Linear Support Vector Classifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier  # Ensemble models
from sklearn.linear_model import LogisticRegression  # Logistic Regression classifier

# ⚙ Grid & pipeline setup for LinearSVC
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay,f1_score
from imblearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import warnings

# ⚖ Handling imbalanced data
from imblearn.over_sampling import SMOTE, RandomOverSampler  # Oversampling strategies
from imblearn.pipeline import Pipeline                       # Create pipelines with sampling

# 🔄 Text augmentation (custom) - synonym replacement
import random                            # For reproducibility in random operations
from nltk.corpus import wordnet          # WordNet to find synonyms

# 🔄 Data cleaning
import re
import nltk
from nltk.corpus import stopwords

# ✅ Download required resources
nltk.download('stopwords')
nltk.download('wordnet')

# ⚙ General setup
import warnings
warnings.filterwarnings('ignore')        # ✔ Ignore warnings to keep output clean

# Set random_state everywhere to ensure reproducible results
random_state = 42

# ✅ Load & preview data

# Load data from CSV file (make sure the path matches your environment)
df = pd.read_csv("data/rtdx.csv")

# Show first few rows to understand structure
print("🔍 First few rows:")
print(df.head())

# Show dataset info: columns, data types, nulls etc.
print("\n📊 Dataset info:")
print(df.info())
# احسب ترتيب الفئات بناءً على عدد مرات الظهور
order = df['label'].value_counts().index

# Check distribution of emotion classes
print("\n⚖ Class distribution:")
print(df['label'].value_counts())
# Plot class distribution for better visualization
plt.figure(figsize=(12,6))
sns.countplot(y='label', data=df, order=order, palette='viridis')
plt.title('Distribution of Emotion Classes')
plt.show()

import re
import nltk
from nltk.corpus import stopwords


# ✅ Download required resources (تعمل مرة واحدة)
nltk.download('stopwords')
nltk.download('wordnet')

# ✏ Initialize tools
stop_words = set(stopwords.words('english'))


# 🧽 Define text cleaning function
def clean_text(text):
    text = str(text).lower()                               # 🔡 Convert to lowercase
    text = re.sub(r'[^a-z\s]', '', text)                    # ✂ Remove numbers & special chars
    tokens = text.split()                                   # 🪙 Tokenize text into words
    tokens = [w for w in tokens if w not in stop_words]     # 🚫 Remove stopwords
    return ' '.join(tokens)

# 🛠 Apply cleaning to the dataset
df['text'] = df['text'].apply(clean_text)

# ✅ Check sample after cleaning
df['text'].head()

# Split the data into training & test sets (80% train, 20% test)
# We stratify on labels to keep same class distribution
X_train, X_test, y_train, y_test = train_test_split(
    df['text'],
    df['label'],
    test_size=0.1,
    random_state=42,
    stratify=df['label']
)

print("✅ Train size:", len(X_train))
print("✅ Test size :", len(X_test))

# 📊 5️⃣ Feature Engineering (TF-IDF)
# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    max_features=17000,        # Use up to 17,000 top words
    ngram_range=(1,2),         # Unigrams and bigrams
    stop_words='english',      # Remove common English stopwords
    sublinear_tf=True          # Use sublinear term frequency scaling
)

# Fit and transform text data
X_tfidf = vectorizer.fit_transform(df['text'])
print(f"✅ TF-IDF shape: {X_tfidf.shape}")

# Define sampling strategies
samplers = {
    'SMOTE': SMOTE(random_state=42),
    'RandomOver': RandomOverSampler(random_state=42)
}

print("✅ Samplers ready: SMOTE and RandomOverSampler")

# Example: check class distribution before and after sampling
y = df['label']

print("\n📊 Original class distribution:")
print(y.value_counts())

# Apply RandomOverSampler just to show effect (not for training yet)
X_text = df['text'].to_frame()
X_resampled, y_resampled = samplers['RandomOver'].fit_resample(X_text, y)

print("\n📊 Class distribution after RandomOverSampler:")
print(y_resampled.value_counts())

# Define synonym replacement function
def synonym_replacement(text, n=2):
    words = text.split()
    new_words = words.copy()
    random_word_list = list(set([word for word in words if wordnet.synsets(word)]))
    random.shuffle(random_word_list)
    num_replaced = 0
    for random_word in random_word_list:
        synonyms = wordnet.synsets(random_word)
        if synonyms:
            synonym = synonyms[0].lemmas()[0].name()
            new_words = [synonym if word == random_word else word for word in new_words]
            num_replaced += 1
        if num_replaced >= n:  # replace up to n words
            break
    return ' '.join(new_words)

# Apply augmentation to training data
X_aug = X_train.apply(lambda x: synonym_replacement(x, n=2))

# Combine original + augmented
X_all = pd.concat([X_train, X_aug])
y_all = pd.concat([y_train, y_train])

print(f"✅ Augmented samples created: {len(X_aug)}")
print(f"📊 Total training samples after augmentation: {len(X_all)}")

# ⚙ Grid & pipeline setup for LogisticRegression


# Set random state for reproducibility
random_state = 42

# Param grid to tune TF-IDF & LogisticRegression hyperparameters
param_grid = {
    'tfidf__max_features': [5000, 10000, 15000],
    'tfidf__ngram_range': [(1,1), (1,2)],
    'clf__C': [0.1, 1.0, 10.0],
    'clf__penalty': ['l1', 'l2']
}

# Define vectorizer and classifier
vectorizer = TfidfVectorizer(stop_words='english', sublinear_tf=True)
logistic = LogisticRegression(solver='liblinear', max_iter=1000, class_weight='balanced', random_state=random_state)

# Initialize best trackers
best_f1_local = 0
best_model_local = None
best_name_local = ""
best_f1_overall= 0

from sklearn.metrics import classification_report, f1_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

pipeline = Pipeline([
    ('tfidf', vectorizer),
    ('clf', logistic)
])

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring='accuracy',
    verbose=2,
    n_jobs=-1
)

grid.fit(X_train, y_train)
preds = grid.predict(X_test)

print("📊 Classification Report - Original:")
print(classification_report(y_test, preds))

f1 = f1_score(y_test, preds, average='weighted')
print("✅ Weighted F1:", f1)

# اطبع أفضل بارامترات
print("⭐ Best Parameters:", grid.best_params_)

# Confusion matrix
cm = confusion_matrix(y_test, preds, normalize='true') * 100
plt.figure(figsize=(22, 16))  # عريض كفاية ليكبر كل مربع

sns.heatmap(
    cm,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=grid.classes_,
    yticklabels=grid.classes_,
    annot_kws={"size": 12}  # حجم الخط مناسب جدًا عادةً مع ~17 فئة
)

plt.title("Confusion Matrix - LogisticRegression + Original", fontsize=24)
plt.xlabel('Predicted label', fontsize=18)
plt.ylabel('True label', fontsize=18)
plt.xticks(fontsize=14, rotation=45)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()




if f1 > best_f1_local:
    best_f1_local = f1
    best_model_local = grid.best_estimator_
    best_name_local = "Logistic + Original"

    pipeline = Pipeline([
    ('tfidf', vectorizer),
    ('sampler', samplers['SMOTE']),
    ('clf', logistic)
])

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1_weighted', verbose=2, n_jobs=-1)
grid.fit(X_train, y_train)
preds = grid.predict(X_test)

print("📊 Classification Report - SMOTE:")
print(classification_report(y_test, preds))

f1 = f1_score(y_test, preds, average='weighted')
print("Weighted F1:", f1)

cm = confusion_matrix(y_test, preds, normalize='true') * 100
plt.figure(figsize=(22, 16))
sns.heatmap(
    cm,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=grid.classes_,
    yticklabels=grid.classes_,
    annot_kws={"size": 12}  # حجم الخط مناسب جدًا عادةً مع ~17 فئة
)
plt.title("Confusion Matrix - LogisticRegression + SMOTE", fontsize=24)
plt.xlabel('Predicted label', fontsize=18)
plt.ylabel('True label', fontsize=18)
plt.xticks(fontsize=14, rotation=45)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()
if f1 > best_f1_local:
    best_f1_local = f1
    best_model_local = grid.best_estimator_
    best_name_local = "Logistic + SMOTE"

    pipeline = Pipeline([
    ('tfidf', vectorizer),
    ('sampler', samplers['RandomOver']),
    ('clf', logistic)
])

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1_weighted', verbose=2, n_jobs=-1)
grid.fit(X_train, y_train)
preds = grid.predict(X_test)

print("📊 Classification Report - RandomOverSampler:")
print(classification_report(y_test, preds))

f1 = f1_score(y_test, preds, average='weighted')
print("Weighted F1:", f1)

cm = confusion_matrix(y_test, preds, normalize='true') * 100
plt.figure(figsize=(22, 16))
sns.heatmap(
    cm,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=grid.classes_,
    yticklabels=grid.classes_,
    annot_kws={"size": 12}  # حجم الخط مناسب جدًا عادةً مع ~17 فئة
)
plt.title("Confusion Matrix - LogisticRegression + RandomOverSampler", fontsize=24)
plt.xlabel('Predicted label', fontsize=18)
plt.ylabel('True label', fontsize=18)
plt.xticks(fontsize=14, rotation=45)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()
if f1 > best_f1_local:
    best_f1_local = f1
    best_model_local = grid.best_estimator_
    best_name_local = "Logistic + RandomOverSampler"

    # Augment data by synonym replacement
X_aug = X_train.apply(synonym_replacement)
X_all = pd.concat([X_train, X_aug])
y_all = pd.concat([y_train, y_train])

pipeline = Pipeline([
    ('tfidf', vectorizer),
    ('clf', logistic)
])

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1_weighted', verbose=2, n_jobs=-1)
grid.fit(X_all, y_all)
preds = grid.predict(X_test)

print("📊 Classification Report - Augmentation:")
print(classification_report(y_test, preds))

f1 = f1_score(y_test, preds, average='weighted')
print("Weighted F1:", f1)

cm = confusion_matrix(y_test, preds, normalize='true') * 100
plt.figure(figsize=(22, 16))
sns.heatmap(
    cm,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=grid.classes_,
    yticklabels=grid.classes_,
    annot_kws={"size": 12}  # حجم الخط مناسب جدًا عادةً مع ~17 فئة
)
plt.title("Confusion Matrix - LogisticRegression + Augmentation", fontsize=24)
plt.xlabel('Predicted label', fontsize=18)
plt.ylabel('True label', fontsize=18)
plt.xticks(fontsize=14, rotation=45)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()
if f1 > best_f1_local:
    best_f1_local = f1
    best_model_local = grid.best_estimator_
    best_name_local = "Logistic + Augmentation"

    print(f"✅ Best LogisticRegression model: {best_name_local} with weighted F1={best_f1_local:.3f}")

# Update global best if needed
if best_f1_local > best_f1_overall:
    best_f1_overall = best_f1_local
    best_model_overall = best_model_local
    best_name_overall = best_name_local
print(f"✅ Best overall model: {best_name_overall} with weighted F1={best_f1_overall:.3f}")

# Param grid to tune TF-IDF & LinearSVC hyperparameters
param_grid = {
    'tfidf__max_features': [5000, 10000, 15000],
    'tfidf__ngram_range': [(1,1), (1,2)],
    'clf__C': [0.1, 1.0, 10.0]
}

vectorizer = TfidfVectorizer(stop_words='english', sublinear_tf=True)
svc = LinearSVC(max_iter=10000, class_weight='balanced', random_state=42)

best_f1_local = 0
best_model_local = None
best_name_local = ""

pipeline = Pipeline([
    ('tfidf', vectorizer),
    ('clf', svc)
])

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring='f1_weighted',
    verbose=2,
    n_jobs=-1
)

grid.fit(X_train, y_train)
preds = grid.predict(X_test)

print("📊 Classification Report - Original:")
print(classification_report(y_test, preds))

f1 = f1_score(y_test, preds, average='weighted')
print("Weighted F1:", f1)

cm = confusion_matrix(y_test, preds, normalize='true') * 100
plt.figure(figsize=(22, 16))
sns.heatmap(
    cm,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=grid.classes_,
    yticklabels=grid.classes_,
    annot_kws={"size": 12}  # حجم الخط مناسب جدًا عادةً مع ~17 فئة
)
plt.title("Confusion Matrix - LinearSVC + Original", fontsize=24)
plt.xlabel('Predicted label', fontsize=18)
plt.ylabel('True label', fontsize=18)
plt.xticks(fontsize=14, rotation=45)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()
if f1 > best_f1_local:
    best_f1_local = f1
    best_model_local = grid.best_estimator_
    best_name_local = "LinearSVC + Original"

    pipeline = Pipeline([
    ('tfidf', vectorizer),
    ('sampler', samplers['SMOTE']),
    ('clf', svc)
])

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1_weighted', verbose=2, n_jobs=-1)
grid.fit(X_train, y_train)
preds = grid.predict(X_test)

print("📊 Classification Report - SMOTE:")
print(classification_report(y_test, preds))

f1 = f1_score(y_test, preds, average='weighted')
print("Weighted F1:", f1)

cm = confusion_matrix(y_test, preds, normalize='true') * 100
plt.figure(figsize=(22, 16))
sns.heatmap(
    cm,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=grid.classes_,
    yticklabels=grid.classes_,
    annot_kws={"size": 12}  # حجم الخط مناسب جدًا عادةً مع ~17 فئة
)
plt.title("Confusion Matrix - LinearSVC + SMOTE", fontsize=24)
plt.xlabel('Predicted label', fontsize=18)
plt.ylabel('True label', fontsize=18)
plt.xticks(fontsize=14, rotation=45)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()
if f1 > best_f1_local:
    best_f1_local = f1
    best_model_local = grid.best_estimator_
    best_name_local = "LinearSVC + SMOTE"

    pipeline = Pipeline([
    ('tfidf', vectorizer),
    ('sampler', samplers['RandomOver']),
    ('clf', svc)
])

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1_weighted', verbose=2, n_jobs=-1)
grid.fit(X_train, y_train)
preds = grid.predict(X_test)

print("📊 Classification Report - RandomOverSampler:")
print(classification_report(y_test, preds))

f1 = f1_score(y_test, preds, average='weighted')
print("Weighted F1:", f1)

cm = confusion_matrix(y_test, preds, normalize='true') * 100
plt.figure(figsize=(22, 16))
sns.heatmap(
    cm,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=grid.classes_,
    yticklabels=grid.classes_,
    annot_kws={"size": 12}  # حجم الخط مناسب جدًا عادةً مع ~17 فئة
)
plt.title("Confusion Matrix - LinearSVC + RandomOverSampler", fontsize=24)
plt.xlabel('Predicted label', fontsize=18)
plt.ylabel('True label', fontsize=18)
plt.xticks(fontsize=14, rotation=45)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()
if f1 > best_f1_local:
    best_f1_local = f1
    best_model_local = grid.best_estimator_
    best_name_local = "LinearSVC + RandomOverSampler"

    X_aug = X_train.apply(synonym_replacement)
X_all = pd.concat([X_train, X_aug])
y_all = pd.concat([y_train, y_train])

pipeline = Pipeline([
    ('tfidf', vectorizer),
    ('clf', svc)
])

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1_weighted', verbose=2, n_jobs=-1)
grid.fit(X_all, y_all)
preds = grid.predict(X_test)

print("📊 Classification Report - Augmentation:")
print(classification_report(y_test, preds))

f1 = f1_score(y_test, preds, average='weighted')
print("Weighted F1:", f1)

cm = confusion_matrix(y_test, preds, normalize='true') * 100
plt.figure(figsize=(22, 16))
sns.heatmap(
    cm,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=grid.classes_,
    yticklabels=grid.classes_,
    annot_kws={"size": 12}  # حجم الخط مناسب جدًا عادةً مع ~17 فئة
)
plt.title("Confusion Matrix - LinearSVC + Augmentation", fontsize=24)
plt.xlabel('Predicted label', fontsize=18)
plt.ylabel('True label', fontsize=18)
plt.xticks(fontsize=14, rotation=45)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()
if f1 > best_f1_local:
    best_f1_local = f1
    best_model_local = grid.best_estimator_
    best_name_local = "LinearSVC + Augmentation"

    print(f"✅ Best LinearSVC model: {best_name_local} with weighted F1={best_f1_local:.3f}")

# Update global best if needed
if best_f1_local > best_f1_overall:
    best_f1_overall = best_f1_local
    best_model_overall = best_model_local
    best_name_overall = best_name_local

    # ⚙ Grid & pipeline setup for RandomForest
from sklearn.ensemble import RandomForestClassifier
# Limit hyperparameter grid to shorten RandomForest search time
param_grid = {
    'tfidf__max_features': [5000],
    'tfidf__ngram_range': [(1,2)],
    'clf__n_estimators': [100]
}

vectorizer = TfidfVectorizer(stop_words='english', sublinear_tf=True)
rf = RandomForestClassifier(random_state=42, class_weight='balanced')

best_f1_local = 0
best_model_local = None
best_name_local = ""

pipeline = Pipeline([
    ('tfidf', vectorizer),
    ('clf', rf)
])

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1_weighted', verbose=2, n_jobs=-1)
grid.fit(X_train, y_train)
preds = grid.predict(X_test)

print("📊 Classification Report - Original:")
print(classification_report(y_test, preds))

f1 = f1_score(y_test, preds, average='weighted')
print("Weighted F1:", f1)

cm = confusion_matrix(y_test, preds, normalize='true') * 100
plt.figure(figsize=(22, 16))
sns.heatmap(
    cm,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=grid.classes_,
    yticklabels=grid.classes_,
    annot_kws={"size": 12}  # حجم الخط مناسب جدًا عادةً مع ~17 فئة
)
plt.title("Confusion Matrix - RF + Original", fontsize=24)
plt.xlabel('Predicted label', fontsize=18)
plt.ylabel('True label', fontsize=18)
plt.xticks(fontsize=14, rotation=45)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()

if f1 > best_f1_local:
    best_f1_local = f1
    best_model_local = grid.best_estimator_
    best_name_local = "RF + Original"

    pipeline = Pipeline([
    ('tfidf', vectorizer),
    ('sampler', samplers['SMOTE']),
    ('clf', rf)
])

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1_weighted', verbose=2, n_jobs=-1)
grid.fit(X_train, y_train)
preds = grid.predict(X_test)

print("📊 Classification Report - SMOTE:")
print(classification_report(y_test, preds))

f1 = f1_score(y_test, preds, average='weighted')
print("Weighted F1:", f1)

cm = confusion_matrix(y_test, preds, normalize='true') * 100
plt.figure(figsize=(22, 16))
sns.heatmap(
    cm,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=grid.classes_,
    yticklabels=grid.classes_,
    annot_kws={"size": 12}  # حجم الخط مناسب جدًا عادةً مع ~17 فئة
)
plt.title("Confusion Matrix - RF + SMOTE", fontsize=24)
plt.xlabel('Predicted label', fontsize=18)
plt.ylabel('True label', fontsize=18)
plt.xticks(fontsize=14, rotation=45)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()
if f1 > best_f1_local:
    best_f1_local = f1
    best_model_local = grid.best_estimator_
    best_name_local = "RF + SMOTE"

    pipeline = Pipeline([
    ('tfidf', vectorizer),
    ('sampler', samplers['RandomOver']),
    ('clf', rf)
])

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1_weighted', verbose=2, n_jobs=-1)
grid.fit(X_train, y_train)
preds = grid.predict(X_test)

print("📊 Classification Report - RandomOverSampler:")
print(classification_report(y_test, preds))

f1 = f1_score(y_test, preds, average='weighted')
print("Weighted F1:", f1)

cm = confusion_matrix(y_test, preds, normalize='true') * 100
plt.figure(figsize=(22, 16))
sns.heatmap(
    cm,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=grid.classes_,
    yticklabels=grid.classes_,
    annot_kws={"size": 12}  # حجم الخط مناسب جدًا عادةً مع ~17 فئة
)
plt.title("Confusion Matrix - RF + RandomOverSampler", fontsize=24)
plt.xlabel('Predicted label', fontsize=18)
plt.ylabel('True label', fontsize=18)
plt.xticks(fontsize=14, rotation=45)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()

if f1 > best_f1_local:
    best_f1_local = f1
    best_model_local = grid.best_estimator_
    best_name_local = "RF + RandomOverSampler"

    X_aug = X_train.apply(synonym_replacement)
X_all = pd.concat([X_train, X_aug])
y_all = pd.concat([y_train, y_train])

pipeline = Pipeline([
    ('tfidf', vectorizer),
    ('clf', rf)
])

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1_weighted', verbose=2, n_jobs=-1)
grid.fit(X_all, y_all)
preds = grid.predict(X_test)

print("📊 Classification Report - Augmentation:")
print(classification_report(y_test, preds))

f1 = f1_score(y_test, preds, average='weighted')
print("Weighted F1:", f1)

cm = confusion_matrix(y_test, preds, normalize='true') * 100
plt.figure(figsize=(22, 16))
sns.heatmap(
    cm,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=grid.classes_,
    yticklabels=grid.classes_,
    annot_kws={"size": 12}  # حجم الخط مناسب جدًا عادةً مع ~17 فئة
)
plt.title("Confusion Matrix - RF + Augmentation", fontsize=24)
plt.xlabel('Predicted label', fontsize=18)
plt.ylabel('True label', fontsize=18)
plt.xticks(fontsize=14, rotation=45)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()
if f1 > best_f1_local:
    best_f1_local = f1
    best_model_local = grid.best_estimator_
    best_name_local = "RF + Augmentation"

    print(f"✅ Best RandomForestClassifier model: {best_name_local} with weighted F1={best_f1_local:.3f}")

# Update global best if needed
if best_f1_local > best_f1_overall:
    best_f1_overall = best_f1_local
    best_model_overall = best_model_local
    best_name_overall = best_name_local

    # ⚙ Ensemble setup: VotingClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

# Define base models
svc = LinearSVC(max_iter=10000)
rf = RandomForestClassifier(random_state=42, class_weight='balanced')
logistic = LogisticRegression(solver='liblinear', class_weight='balanced')

ensemble = VotingClassifier(
    estimators=[
        ('svc', svc),
        ('rf', rf),
        ('logistic', logistic)
    ],
    voting='hard'
)

param_grid = {
    'tfidf__max_features': [5000, 10000, 15000],
    'tfidf__ngram_range': [(1,1), (1,2)]
}

vectorizer = TfidfVectorizer(stop_words='english', sublinear_tf=True)

best_f1_local = 0
best_model_local = None
best_name_local = ""


pipeline = Pipeline([
    ('tfidf', vectorizer),
    ('clf', ensemble)
])

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1_weighted', verbose=2, n_jobs=-1)
grid.fit(X_train, y_train)
preds = grid.predict(X_test)

print("📊 Classification Report - Original:")
print(classification_report(y_test, preds))

f1 = f1_score(y_test, preds, average='weighted')
print("Weighted F1:", f1)

cm = confusion_matrix(y_test, preds, normalize='true') * 100
plt.figure(figsize=(22, 16))
sns.heatmap(
    cm,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=grid.classes_,
    yticklabels=grid.classes_,
    annot_kws={"size": 12}  # حجم الخط مناسب جدًا عادةً مع ~17 فئة
)
plt.title("Confusion Matrix - Ensemble + Original", fontsize=24)
plt.xlabel('Predicted label', fontsize=18)
plt.ylabel('True label', fontsize=18)
plt.xticks(fontsize=14, rotation=45)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()

if f1 > best_f1_local:
    best_f1_local = f1
    best_model_local = grid.best_estimator_
    best_name_local = "Ensemble + Original"

pipeline = Pipeline([
    ('tfidf', vectorizer),
    ('sampler', samplers['SMOTE']),
    ('clf', ensemble)
])

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1_weighted', verbose=2, n_jobs=-1)
grid.fit(X_train, y_train)
preds = grid.predict(X_test)

print("📊 Classification Report - SMOTE:")
print(classification_report(y_test, preds))

f1 = f1_score(y_test, preds, average='weighted')
print("Weighted F1:", f1)

cm = confusion_matrix(y_test, preds, normalize='true') * 100
plt.figure(figsize=(22, 16))
sns.heatmap(
    cm,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=grid.classes_,
    yticklabels=grid.classes_,
    annot_kws={"size": 12}  # حجم الخط مناسب جدًا عادةً مع ~17 فئة
)
plt.title("Confusion Matrix - Ensemble + SMOTE", fontsize=24)
plt.xlabel('Predicted label', fontsize=18)
plt.ylabel('True label', fontsize=18)
plt.xticks(fontsize=14, rotation=45)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()

if f1 > best_f1_local:
    best_f1_local = f1
    best_model_local = grid.best_estimator_
    best_name_local = "Ensemble + SMOTE"

    pipeline = Pipeline([
    ('tfidf', vectorizer),
    ('sampler', samplers['RandomOver']),
    ('clf', ensemble)
])

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1_weighted', verbose=2, n_jobs=-1)
grid.fit(X_train, y_train)
preds = grid.predict(X_test)

print("📊 Classification Report - RandomOverSampler:")
print(classification_report(y_test, preds))

f1 = f1_score(y_test, preds, average='weighted')
print("Weighted F1:", f1)

cm = confusion_matrix(y_test, preds, normalize='true') * 100
plt.figure(figsize=(22, 16))
sns.heatmap(
    cm,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=grid.classes_,
    yticklabels=grid.classes_,
    annot_kws={"size": 12}  # حجم الخط مناسب جدًا عادةً مع ~17 فئة
)
plt.title("Confusion Matrix - Ensemble + RandomOverSampler", fontsize=24)
plt.xlabel('Predicted label', fontsize=18)
plt.ylabel('True label', fontsize=18)
plt.xticks(fontsize=14, rotation=45)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()

if f1 > best_f1_local:
    best_f1_local = f1
    best_model_local = grid.best_estimator_
    best_name_local = "Ensemble + RandomOverSampler"

    X_aug = X_train.apply(synonym_replacement)
X_all = pd.concat([X_train, X_aug])
y_all = pd.concat([y_train, y_train])

pipeline = Pipeline([
    ('tfidf', vectorizer),
    ('clf', ensemble)
])

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1_weighted', verbose=2, n_jobs=-1)
grid.fit(X_all, y_all)
preds = grid.predict(X_test)

print("📊 Classification Report - Augmentation:")
print(classification_report(y_test, preds))

f1 = f1_score(y_test, preds, average='weighted')
print("Weighted F1:", f1)

cm = confusion_matrix(y_test, preds, normalize='true') * 100
plt.figure(figsize=(22, 16))
sns.heatmap(
    cm,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=grid.classes_,
    yticklabels=grid.classes_,
    annot_kws={"size": 12}  # حجم الخط مناسب جدًا عادةً مع ~17 فئة
)
plt.title("Confusion Matrix - Ensemble + Augmentation", fontsize=24)
plt.xlabel('Predicted label', fontsize=18)
plt.ylabel('True label', fontsize=18)
plt.xticks(fontsize=14, rotation=45)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()

if f1 > best_f1_local:
    best_f1_local = f1
    best_model_local = grid.best_estimator_
    best_name_local = "Ensemble + Augmentation"

    print(f"✅ Best Ensemble model: {best_name_local} with weighted F1={best_f1_local:.3f}")

# Update global best if needed
if best_f1_local > best_f1_overall:
    best_f1_overall = best_f1_local
    best_model_overall = best_model_local
    best_name_overall = best_name_local

    # ✅ Predict using the final best model
final_preds = best_model_overall.predict(X_test)

# 📋 Print full classification report
report = classification_report(y_test, final_preds, digits=3)
print("📊 Final Classification Report:")
print(report)

# 📊 Plot confusion matrix
cm = confusion_matrix(y_test, final_preds, normalize='true') * 100
plt.figure(figsize=(22, 16))
#  heatmap
sns.heatmap(
    cm,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=best_model_overall.classes_,
    yticklabels=best_model_overall.classes_,
    annot_kws={"size": 12}
)

plt.title(f"Confusion Matrix - {best_name_overall}", fontsize=24)
plt.xlabel('Predicted label', fontsize=18)
plt.ylabel('True label', fontsize=18)
plt.xticks(fontsize=14, rotation=45)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()

import joblib

# Save the best model pipeline (includes vectorizer & classifier)
joblib.dump(best_model_overall, "best_emotion_model.joblib")
print("✅ Best model saved as best_emotion_model.joblib")