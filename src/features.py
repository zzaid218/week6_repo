from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from gensim.models import Word2Vec
import numpy as np



def extract_features(X_train, X_test, method="tfidf"):
    if method == "tfidf":
        vectorizer = TfidfVectorizer(max_features=5000)
    elif method == "bow":
        vectorizer = CountVectorizer(max_features=5000)
    else:
        raise ValueError("Invalid method")

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    return X_train_vec, X_test_vec, vectorizer



def train_word2vec(corpus):
    sentences = [str(text).split() for text in corpus]

    model = Word2Vec(
        sentences,
        vector_size=100,
        window=5,
        min_count=2,
        workers=4
    )

    return model



def get_embedding_vector(text, model):
    words = str(text).split()
    vectors = []

    for word in words:
        if word in model.wv:
            vectors.append(model.wv[word])

    
    if len(vectors) == 0:
        return np.zeros(model.vector_size)

    return np.mean(vectors, axis=0)


def extract_word2vec_features(X_train, X_test):
    w2v_model = train_word2vec(X_train)

    X_train_vec = np.array([
        get_embedding_vector(t, w2v_model) for t in X_train
    ])

    X_test_vec = np.array([
        get_embedding_vector(t, w2v_model) for t in X_test
    ])

    return X_train_vec, X_test_vec, w2v_model