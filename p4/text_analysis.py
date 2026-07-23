import os
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

def simple_fa_tokenizer(text):
    """Simple Persian text tokenizer and cleaning"""
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip().split()

def get_simple_word2vec_analogy(sentences, vector_size=50):
    # Extract unique words
    all_words = list(set([w for s in sentences for w in simple_fa_tokenizer(s)]))
    word2idx = {w: i for i, w in enumerate(all_words)}
    
    # Build Co-occurrence Matrix for extracting semantic vectors
    vocab_len = len(all_words)
    co_matrix = np.zeros((vocab_len, vocab_len))
    
    for s in sentences:
        tokens = simple_fa_tokenizer(s)
        for i, t1 in enumerate(tokens):
            for j, t2 in enumerate(tokens):
                if i != j:
                    co_matrix[word2idx[t1]][word2idx[t2]] += 1.0

    # Apply SVD to create lower-dimensional word vectors
    svd = TruncatedSVD(n_components=min(vector_size, vocab_len - 1 if vocab_len > 1 else 1), random_state=42)
    word_vectors = svd.fit_transform(co_matrix)
    
    # Build vector for each sentence (average of its word vectors)
    sentence_vectors = []
    for s in sentences:
        tokens = simple_fa_tokenizer(s)
        vecs = [word_vectors[word2idx[w]] for w in tokens if w in word2idx]
        if vecs:
            sentence_vectors.append(np.mean(vecs, axis=0))
        else:
            sentence_vectors.append(np.zeros(word_vectors.shape[1]))
            
    return np.array(sentence_vectors)

def main():
    file_path = "sentences.txt"
    if not os.path.exists(file_path):
        print(f"File {file_path} not found!")
        return

    with open(file_path, "r", encoding="utf-8") as f:
        raw_sentences = [line.strip() for line in f if line.strip()]

    print(f"Loaded {len(raw_sentences)} sentences from {file_path}.\n")

    # 1. TF-IDF Word Level
    tfidf_vec = TfidfVectorizer(tokenizer=simple_fa_tokenizer, token_pattern=None)
    X_tfidf = tfidf_vec.fit_transform(raw_sentences).toarray()

    # 2. Word2Vec 
    X_w2v = get_simple_word2vec_analogy(raw_sentences, vector_size=10)

    # 3. TF-IDF(Subword/N-gram Character Level)
    ngram_vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4))
    X_ngram = ngram_vec.fit_transform(raw_sentences).toarray()

    # SVD 2d for all methods
    svd_2d = TruncatedSVD(n_components=2, random_state=42)
    X_tfidf_svd = svd_2d.fit_transform(X_tfidf)
    X_w2v_svd = svd_2d.fit_transform(X_w2v)
    X_ngram_svd = svd_2d.fit_transform(X_ngram)

    # calculating cosine similarity between sen1 & sen2 
    sim_tfidf = cosine_similarity([X_tfidf[0]], [X_tfidf[1]])[0][0]
    sim_w2v = cosine_similarity([X_w2v[0]], [X_w2v[1]])[0][0]
    sim_ngram = cosine_similarity([X_ngram[0]], [X_ngram[1]])[0][0]

    # output
    print("=" * 60)
    print("      Project 1 Results: NLP, SVD & Semantic Similarity")
    print("=" * 60)
    
    print("\n* SVD Dimensionality Reduction Shapes (Reduced to 2 Components):")
    print(" - TF-IDF Shape before/after SVD:     ", X_tfidf.shape, "->", X_tfidf_svd.shape)
    print(" - Word2Vec Shape before/after SVD:   ", X_w2v.shape, "->", X_w2v_svd.shape)
    print(" - Subword Embedding before/after SVD:", X_ngram.shape, "->", X_ngram_svd.shape)

    print("\n* Semantic Similarity Between Sentence 1 and 2:")
    print(f" 1. Sentence 1: '{raw_sentences[0]}'")
    print(f" 2. Sentence 2: '{raw_sentences[1]}'")
    print("-" * 50)
    print(f" - TF-IDF (Word Level) Similarity : {sim_tfidf:.4f}")
    print(f" - Word2Vec (Semantic Matrix) Sim : {sim_w2v:.4f}")
    print(f" - Subword N-gram Similarity       : {sim_ngram:.4f}")

    print("\n"+"=" * 60)

if __name__ == "__main__":
    main()