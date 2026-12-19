Sentence Transformer Model Comparison
Objective
Compare three Sentence Transformer models to identify the most suitable embedding model for the NLP RAG project.
Models evaluated
1. all-MiniLM-L6-v2
2. paraphrase-multilingual-MiniLM-L12-v2
3. multilingual-e5-small
Evaluation metrics
- Embedding dimensions
- Encoding time
- Positive semantic similarity
- Negative semantic similarity
- Similarity gap
- English and Arabic performance
Results
Model	Dimensions	Similarity gap
MiniLM	384	0.3402
Multilingual MiniLM	384	0.7802
Multilingual E5	384	0.1233
Conclusion
Based on the preliminary experiment, paraphrase-multilingual-MiniLM-L12-v2 achieved the highest similarity gap of 0.7802.

It demonstrated the strongest separation between semantically related and unrelated sentence pairs in both English and Arabic.

Therefore, it is the preliminary recommended model for the NLP RAG project because of its multilingual capabilities and balanced performance.

Further evaluation on a larger retrieval dataset is recommended before final deployment.