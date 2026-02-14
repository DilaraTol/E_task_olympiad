import sklearn
import pandas as pd
import numpy as np


# REPLACE TO YOUR FEATURE EXTRACTOR
def extract_features(text_list):
    feature_list = []
    for text in text_list:
        words = text.lower().split()
        feature = words[0]
        feature_list.append(feature)
    return feature_list


# REPLACE TO YOUR MODEL
class Model():
    def __init__(self):
        self.vocab = dict()

    def fit(self, X_list, y_list):
        for X, y in zip(X_list, y_list):
            self.vocab[X] = y
        self.default_category = y

    def predict_sample(self, X):
        if X in self.vocab:
            return self.vocab[X]
        return self.default_category

    def predict(self, X_list):
        answer = []
        for X in X_list:
            answer.append(self.predict_sample(X))
        return answer


def read_data_known(file_path):
    df = pd.read_csv(file_path, sep='\t')

    df = df[df['category'] != 'UNKNOWN']

    N = len(df)
    df_train = df.iloc[:N // 2]
    df_test = df.iloc[N // 2:]

    y_train = df_train['category'].str.strip().tolist()
    y_test = df_test['category'].str.strip().tolist()

    X_train = extract_features(df_train['text'].tolist())
    X_test = extract_features(df_test['text'].tolist())
    return X_train, y_train, X_test, y_test


def read_data(file_path):
    df = pd.read_csv(file_path, sep='\t')

    df_train = df[df['category'] != 'UNKNOWN']
    df_test = df[df['category'] == 'UNKNOWN']

    y_train = df_train['category'].str.strip().tolist()

    X_train = extract_features(df_train['text'].tolist())
    X_test = extract_features(df_test['text'].tolist())
    return X_train, y_train, X_test



MODE = "SUBMIT" # "SUBMIT" OR "LOCAL"


# READ DATA
if MODE == "LOCAL":
    X_train, y_train, X_test, y_test = read_data_known("input.txt")
else:
    X_train, y_train, X_test = read_data("input.txt")
    y_test = None


# TRAIN MODEL
model = Model()
model.fit(X_train, y_train)
y_predict = model.predict(X_test)


# OPTIONAL METRICS ONLY FOR LOCAL TEST
if y_test:
    ok = (np.array(y_test) == np.array(y_predict)).sum()
    accuracy = ok / len(y_test) * 100
    print("ACCURACY:", accuracy)


# WRITE ANSWER
with open("output.txt", "w") as f:
    f.write("\n".join(y_predict) + '\n')
