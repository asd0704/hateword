import pandas as pd
from sklearn.model_selection import train_test_split
from collections import Counter
import torch
import os

def load_and_process_data():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    data_path = os.path.join(project_root, "data", "cleaned", "cleaned_data.csv")
    df = pd.read_csv(data_path)

    df = df.dropna(subset=['clean_tweet'])
    df = df[df['clean_tweet'].str.strip() != ""]
    df['clean_tweet'] = df['clean_tweet'].astype(str)

    X = df['clean_tweet']
    y = df['class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    def build_vocab(texts, max_vocab_size=5000):
        counter = Counter()
        for text in texts:
            counter.update(str(text).lower().split())

        most_common = counter.most_common(max_vocab_size)
        vocab = {word: idx+2 for idx, (word, _) in enumerate(most_common)}

        vocab["<PAD>"] = 0
        vocab["<UNK>"] = 1

        return vocab

    vocab = build_vocab(X_train)

    def text_to_sequence(text):
        return [vocab.get(word, 1) for word in str(text).lower().split()]

    def pad_sequence(seq, max_len=50):
        if len(seq) < max_len:
            return seq + [0]*(max_len - len(seq))
        return seq[:max_len]

    X_train_seq = [pad_sequence(text_to_sequence(text)) for text in X_train]
    X_test_seq = [pad_sequence(text_to_sequence(text)) for text in X_test]

    X_train_tensor = torch.tensor(X_train_seq, dtype=torch.long)
    X_test_tensor = torch.tensor(X_test_seq, dtype=torch.long)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.long)
    y_test_tensor = torch.tensor(y_test.values, dtype=torch.long)

    return X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor, vocab