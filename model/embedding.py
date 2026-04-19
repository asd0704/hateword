import numpy as np

def load_glove_embeddings(glove_path):
    embeddings_index = {}

    with open(glove_path, encoding='utf-8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            vector = np.asarray(values[1:], dtype='float32')
            embeddings_index[word] = vector

    print(f"Loaded {len(embeddings_index)} word vectors.")
    return embeddings_index


def create_embedding_matrix(vocab, embeddings_index, embedding_dim=100):
    vocab_size = len(vocab)
    embedding_matrix = np.zeros((vocab_size, embedding_dim))

    found = 0

    for word, idx in vocab.items():
        vector = embeddings_index.get(word)
        if vector is not None:
            embedding_matrix[idx] = vector
            found += 1
        else:
            # 🔥 FIX: use small random instead of large noise
            embedding_matrix[idx] = np.random.normal(scale=0.1, size=(embedding_dim,))

    print(f"GloVe coverage: {found}/{vocab_size} = {found/vocab_size:.2f}")

    return embedding_matrix