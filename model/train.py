import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pickle
from sklearn.utils.class_weight import compute_class_weight

from model import LSTMClassifier
from preprocessing import load_and_process_data
from embedding import load_glove_embeddings, create_embedding_matrix

def train_model():
    print("Loading and processing data...")
    X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor, vocab = load_and_process_data()
    
    vocab_size = len(vocab)
    print(f"Vocab size: {vocab_size}")

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    glove_path = os.path.join(project_root, "data", "glove", "glove.6B.100d.txt")
    print("Loading GloVe embeddings...")
    embeddings_index = load_glove_embeddings(glove_path)
    
    embedding_dim = 100
    embedding_matrix = create_embedding_matrix(vocab, embeddings_index, embedding_dim)

    print("Initializing model...")
    model = LSTMClassifier(
        vocab_size,
        embedding_dim,
        hidden_dim=128,
        output_dim=3,
        embedding_matrix=embedding_matrix
    )

    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train_tensor.numpy()),
        y=y_train_tensor.numpy()
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 10
    batch_size = 64

    print("Starting training...")
    for epoch in range(epochs):
        model.train()

        perm = torch.randperm(len(X_train_tensor))
        X_train = X_train_tensor[perm]
        y_train = y_train_tensor[perm]

        total_loss = 0

        for i in range(0, len(X_train), batch_size):
            X_batch = X_train[i:i+batch_size]
            y_batch = y_train[i:i+batch_size]

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")
        
    print("Evaluating model...")
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_tensor)
        _, predicted = torch.max(test_outputs, 1)
        correct = (predicted == y_test_tensor).sum().item()
        accuracy = correct / len(y_test_tensor)
        print(f"Test Accuracy: {accuracy * 100:.2f}%")

    models_dir = os.path.join(project_root, "models")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "hateword_model.pth")
    vocab_path = os.path.join(models_dir, "vocab.pkl")
    torch.save(model.state_dict(), model_path)
    with open(vocab_path, "wb") as f:
        pickle.dump(vocab, f)
    
    print(f"Model saved to {model_path}")
    print(f"Vocab saved to {vocab_path}")

if __name__ == "__main__":
    train_model()