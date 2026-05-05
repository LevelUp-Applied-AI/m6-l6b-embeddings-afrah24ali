
# Embedding Visualization Analysis

The GloVe word embedding plots show that words within the same semantic categories tend to cluster together in 2D space. For example, sports-related terms and technology-related words form relatively tight groups, indicating that GloVe captures basic semantic similarity. However, there is some overlap between categories such as business and technology, which suggests that word-level embeddings struggle with context and polysemy.

In contrast, the DistilBERT document embeddings produce more clearly separated clusters for BBC News articles. Articles from categories like politics, sport, and entertainment are grouped more distinctly, showing that document-level embeddings capture contextual meaning more effectively. The t-SNE visualizations provide clearer cluster separation compared to PCA, although they may distort global distances.

Overall, the comparison shows that document embeddings (DistilBERT) preserve higher-level semantic structure better than word embeddings (GloVe), especially for longer texts with contextual information.