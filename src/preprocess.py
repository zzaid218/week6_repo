from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
import string

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()

    text = re.sub(r'http\S+|www\S+', '', text)

    text = text.translate(str.maketrans('', '', string.punctuation))

    text = re.sub(r'\d+', '', text)

    words = text.split()

    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]

    return " ".join(words)

def preprocess_dataset(df, text_col):
    df[text_col] = df[text_col].apply(clean_text)
    return df