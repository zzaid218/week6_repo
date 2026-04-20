import pandas as pd
 
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression



def load_dataset(file_path):
    df = pd.read_csv(file_path)
    return df

def split_data(df, text_col, label_col):
    X = df[text_col]
    y = df[label_col]

    return train_test_split(X, y, test_size=0.2, random_state=42)

def train_model(X_train, y_train, model_name="naive_bayes"):
    if model_name == "naive_bayes":
        model = MultinomialNB()
    elif model_name == "logistic_regression":
        model = LogisticRegression(max_iter=200)
    else:
        raise ValueError("Invalid model")

    model.fit(X_train, y_train)
    return model

def save_model(model, vectorizer, model_path="models/model.pkl", vectorizer_path="models/vectorizer.pkl"):
    import pickle

    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    with open(vectorizer_path, "wb") as f:
        pickle.dump(vectorizer, f)