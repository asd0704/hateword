import argparse
import torch
import pickle
import numpy as np
import os
from train import train_model
from model import LSTMClassifier

def predict_hateword(text):
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    vocab_path = os.path.join(project_root, "models", "vocab.pkl")
    model_path = os.path.join(project_root, "models", "hateword_model.pth")
    
    if not os.path.exists(vocab_path) or not os.path.exists(model_path):
        print("❌ Model or vocabulary not found. Please run '--train' first.")
        return
        
    print("Loading vocabulary...")
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
        
    vocab_size = len(vocab)
    embedding_dim = 100
    
    print("Initializing model architecture...")
    dummy_matrix = np.zeros((vocab_size, embedding_dim))
    
    model = LSTMClassifier(
        vocab_size,
        embedding_dim,
        hidden_dim=128,
        output_dim=3,
        embedding_matrix=dummy_matrix
    )
    
    print("Loading model weights...")
    # Add map_location=torch.device('cpu') inside load just in case
    model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
    model.eval()
    
    print(f"Predicting text: '{text}'")
    # Text to sequence
    seq = [vocab.get(word, vocab.get("<UNK>", 1)) for word in str(text).lower().split()]
    # Pad sequence
    max_len = 50
    if len(seq) < max_len:
        seq = seq + [0]*(max_len - len(seq))
    else:
        seq = seq[:max_len]
        
    tensor = torch.tensor([seq], dtype=torch.long)
    
    classes = {0: "Hate Speech", 1: "Offensive Language", 2: "Neither"}
    
    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        prediction_label = classes.get(predicted.item(), "Unknown")
        print(f"\n=> Result: {prediction_label} (Confidence: {confidence.item()*100:.2f}%)")

def main():
    parser = argparse.ArgumentParser(description="Hate Word Detection Module")
    parser.add_argument("--train", action="store_true", help="Train and evaluate the Hate Word Detection model")
    parser.add_argument("--predict", type=str, help="Make a prediction on a sample string of text")
    
    args = parser.parse_args()
    
    if args.train:
        train_model()
    elif args.predict:
        predict_hateword(args.predict)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
