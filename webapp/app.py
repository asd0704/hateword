from flask import Flask, render_template, request, jsonify
import torch
import pickle
import numpy as np
import os
import sys

# Allow importing from the root directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from model.model import LSTMClassifier

app = Flask(__name__)

# Load model and vocabulary globally to keep endpoints fast
try:
    with open("../models/vocab.pkl", "rb") as f:
        vocab = pickle.load(f)
    print("UI: Vocabulary loaded.")
    
    vocab_size = len(vocab)
    embedding_dim = 100
    
    dummy_matrix = np.zeros((vocab_size, embedding_dim))
    
    model = LSTMClassifier(
        vocab_size,
        embedding_dim,
        hidden_dim=128,
        output_dim=3,
        embedding_matrix=dummy_matrix
    )
    
    model.load_state_dict(torch.load("../models/hateword_model.pth", map_location=torch.device("cpu")))
    model.eval()
    print("UI: Model weights loaded.")
except Exception as e:
    print(f"Error loading models: {e}")
    vocab = {}
    model = None

classes = {0: "Hate Speech", 1: "Offensive", 2: "Neutral"}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if not model or not vocab:
        return jsonify({"error": "Model not loaded properly"}), 500
        
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "No text provided"}), 400
        
    text = data["text"].strip()
    if not text:
        return jsonify({"error": "Empty text provided"}), 400

    # Process text
    seq = [vocab.get(word, vocab.get("<UNK>", 1)) for word in str(text).lower().split()]
    max_len = 50
    if len(seq) < max_len:
        seq = seq + [0] * (max_len - len(seq))
    else:
        seq = seq[:max_len]
        
    tensor = torch.tensor([seq], dtype=torch.long)
    
    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        
        label = classes.get(predicted.item(), "Unknown")
        conf_score = round(confidence.item() * 100, 2)
        
    return jsonify({
        "label": label,
        "confidence": conf_score
    })

if __name__ == "__main__":
    # Start the local development server
    app.run(debug=True, port=5000)
