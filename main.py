from src.train import load_dataset, save_model, train_model, split_data
from src.preprocess import preprocess_dataset
from src.features import extract_features, extract_word2vec_features
from src.evaluate import evaluate_model

df = load_dataset("data/imdb.csv")
df = preprocess_dataset(df, "review")

X_train, X_test, y_train, y_test = split_data(df, "review", "sentiment")

X_train_tfidf, X_test_tfidf, vectorizer = extract_features(X_train, X_test)

tfidf_model = train_model(X_train_tfidf, y_train)

print("\nTF-IDF Model Results:")
evaluate_model(tfidf_model, X_test_tfidf, y_test)

X_train_w2v, X_test_w2v, w2v_model = extract_word2vec_features(X_train, X_test)

w2v_classifier = train_model(X_train_w2v, y_train, model_name="logistic_regression")

print("\nWord2Vec Model Results:")
evaluate_model(w2v_classifier, X_test_w2v, y_test)

save_model(tfidf_model, vectorizer,
           model_path="models/best_model.pkl",
           vectorizer_path="models/vectorizer.pkl")