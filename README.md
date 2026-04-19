# 🛡️ Hate Speech Detection System

A deep learning-powered hate speech detection system that classifies text into three categories: **Hate Speech**, **Offensive Language**, and **Neutral**. Built with PyTorch and Flask, this project provides both a command-line interface and an interactive web application.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10.0-red.svg)
![Flask](https://img.shields.io/badge/Flask-3.1.3-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## ✨ Features

- **LSTM-based Neural Network** for accurate text classification
- **GloVe Word Embeddings** (100-dimensional) for semantic understanding
- **Three-class Classification**: Hate Speech, Offensive Language, and Neutral
- **Interactive Web Interface** with real-time predictions
- **Command-line Interface** for training and inference
- **Pre-trained Model** ready for immediate use
- **Confidence Scores** for each prediction

---

## 📁 Project Structure

```
.
├── data/
│   ├── raw/                    # Original labeled dataset
│   ├── cleaned/                # Preprocessed data
│   └── glove/                  # GloVe embeddings
├── model/
│   ├── main.py                 # CLI entry point
│   ├── model.py                # LSTM model architecture
│   ├── train.py                # Training pipeline
│   ├── preprocessing.py        # Data preprocessing
│   ├── embedding.py            # Embedding utilities
│   └── eda.py                  # Exploratory data analysis
├── models/
│   ├── hateword_model.pth      # Trained model weights
│   └── vocab.pkl               # Vocabulary mapping
├── webapp/
│   ├── app.py                  # Flask application
│   ├── templates/              # HTML templates
│   └── static/                 # CSS and assets
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Virtual environment (recommended)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd <project-directory>
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download GloVe embeddings** (if not included)
   
   Download `glove.6B.100d.txt` from [GloVe website](https://nlp.stanford.edu/projects/glove/) and place it in `data/glove/`

---

## 💻 Usage

### Web Application

Launch the interactive web interface:

```bash
cd webapp
python app.py
```

Then open your browser and navigate to `http://localhost:5000`

The web interface allows you to:
- Enter text in real-time
- Get instant predictions with confidence scores
- See classification results with visual feedback

### Command Line Interface

#### Train the Model

```bash
cd model
python main.py --train
```

This will:
- Load and preprocess the dataset
- Build vocabulary from training data
- Initialize the LSTM model with GloVe embeddings
- Train the model and save weights to `models/`
- Display training metrics and evaluation results

#### Make Predictions

```bash
cd model
python main.py --predict "Your text here"
```

Example:
```bash
python main.py --predict "I love this community!"
```

Output:
```
=> Result: Neutral (Confidence: 94.32%)
```

---

## 🧠 Model Architecture

The system uses an **LSTM (Long Short-Term Memory)** neural network with the following architecture:

- **Embedding Layer**: 100-dimensional GloVe pre-trained embeddings
- **LSTM Layer**: 128 hidden units with bidirectional processing
- **Dropout**: 0.5 for regularization
- **Fully Connected Layer**: Maps LSTM output to 3 classes
- **Softmax Activation**: Produces probability distribution

### Model Specifications

| Parameter | Value |
|-----------|-------|
| Vocabulary Size | Dynamic (based on training data) |
| Embedding Dimension | 100 |
| Hidden Dimension | 128 |
| Output Classes | 3 (Hate Speech, Offensive, Neutral) |
| Max Sequence Length | 50 tokens |

---

## 📊 Dataset

The model is trained on labeled text data with three categories:

- **Class 0**: Hate Speech
- **Class 1**: Offensive Language
- **Class 2**: Neutral/Neither

Data preprocessing includes:
- Text normalization and cleaning
- Tokenization
- Vocabulary building with special tokens (`<PAD>`, `<UNK>`)
- Sequence padding/truncating to fixed length

---

## 🎯 Performance

The model achieves strong performance across all three classes with balanced precision and recall. Training includes:

- **Loss Function**: Cross-Entropy Loss
- **Optimizer**: Adam
- **Evaluation Metrics**: Accuracy, Precision, Recall, F1-Score
- **Validation**: Train/test split for model evaluation

---

## 🛠️ Technologies Used

- **PyTorch**: Deep learning framework
- **Flask**: Web application framework
- **NLTK**: Natural language processing
- **NumPy & Pandas**: Data manipulation
- **Scikit-learn**: Machine learning utilities
- **Matplotlib & Seaborn**: Data visualization
- **GloVe**: Pre-trained word embeddings

---

## 📝 API Reference

### Web API Endpoint

**POST** `/predict`

Request body:
```json
{
  "text": "Your text to classify"
}
```

Response:
```json
{
  "label": "Neutral",
  "confidence": 94.32
}
```

---

## 🔧 Configuration

### Model Hyperparameters

Edit `model/train.py` to adjust:
- Learning rate
- Batch size
- Number of epochs
- Hidden dimensions
- Dropout rate

### Web Server Settings

Edit `webapp/app.py` to configure:
- Port number (default: 5000)
- Debug mode
- Model paths

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🙏 Acknowledgments

- **GloVe** embeddings by Stanford NLP Group
- **PyTorch** team for the excellent deep learning framework
- Dataset contributors and the open-source community

---

## 📧 Contact

For questions, issues, or suggestions, please open an issue on GitHub or contact the maintainers.

---

## 🔮 Future Enhancements

- [ ] Support for multiple languages
- [ ] Real-time streaming predictions
- [ ] Model explainability with attention visualization
- [ ] REST API with authentication
- [ ] Docker containerization
- [ ] Transformer-based models (BERT, RoBERTa)
- [ ] Batch prediction support
- [ ] Model performance monitoring dashboard

---

<div align="center">
  <strong>Built with ❤️ using PyTorch and Flask</strong>
</div>
