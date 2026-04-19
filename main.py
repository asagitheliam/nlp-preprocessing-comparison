import nltk
import spacy
import string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# download NLTK data
nltk.download('punkt')
nltk.download('stopwords')

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Input text
texts = [
    "I love studying Natural Language Processing.",
    "NLP is fun and very interesting!",
    "I am learning Python for text processing."
]

# ---------------------------
# NLTK preprocessing
# ---------------------------
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def nltk_preprocess(text):
    tokens = nltk.word_tokenize(text)  # Tokenization
    tokens = [t.lower() for t in tokens]  # Lowercasing
    tokens = [t for t in tokens if t not in string.punctuation]  # remove punctuation
    tokens = [t for t in tokens if t not in stop_words]  # stopword removal
    stems = [stemmer.stem(t) for t in tokens]  # stemming
    return stems

# ---------------------------
# spaCy preprocessing
# ---------------------------
def spacy_preprocess(text):
    doc = nlp(text)
    tokens = [token.text.lower() for token in doc]  # tokenization + lowercase
    tokens = [t for t in tokens if t not in string.punctuation]
    tokens = [t for t in tokens if not nlp.vocab[t].is_stop]
    lemmas = [token.lemma_ for token in doc if token.text not in string.punctuation]
    return lemmas

# Apply preprocessing
nltk_results = [nltk_preprocess(t) for t in texts]
spacy_results = [spacy_preprocess(t) for t in texts]

print("NLTK:", nltk_results)
print("spaCy:", spacy_results)

# ---------------------------
# 4. Gold standard (giả lập để đánh giá)
# ---------------------------
gold = [
    ['love', 'study', 'natural', 'language', 'processing'],
    ['nlp', 'fun', 'interesting'],
    ['learn', 'python', 'text', 'processing']
]

# Flatten for evaluation (simple approach)
def flatten(data):
    return [word for sent in data for word in sent]

nltk_flat = flatten(nltk_results)
spacy_flat = flatten(spacy_results)
gold_flat = flatten(gold)

# align lengths (simple trimming for demo)
min_len = min(len(gold_flat), len(nltk_flat), len(spacy_flat))

gold_flat = gold_flat[:min_len]
nltk_flat = nltk_flat[:min_len]
spacy_flat = spacy_flat[:min_len]

# ---------------------------
# 5. Evaluation function
# ---------------------------
def evaluate(pred, gold):
    print("Accuracy:", accuracy_score(gold, pred))
    print("Precision:", precision_score(gold, pred, average='macro', zero_division=0))
    print("Recall:", recall_score(gold, pred, average='macro', zero_division=0))
    print("F1-score:", f1_score(gold, pred, average='macro', zero_division=0))

print("\n--- NLTK Evaluation ---")
evaluate(nltk_flat, gold_flat)

print("\n--- spaCy Evaluation ---")
evaluate(spacy_flat, gold_flat)