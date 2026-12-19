
# Embedding Dimension Comparison

## 1. Objective

Evaluate how reducing embedding dimensions affects semantic similarity and storage requirements.

## 2. Model

- Model: sentence-transformers/all-MiniLM-L6-v2
- Original dimension: 384
- Reduction method: Principal Component Analysis (PCA)
- Tested dimensions: 384, 256, 128, 64

## 3. Results

| Dimension | Positive Similarity | Negative Similarity | Similarity Gap | Storage Reduction |
|---|---:|---:|---:|---:|
| 384 | 0.6726 | 0.0278 | 0.6448 | 0% |
| 256 | 0.8026 | 0.4510 | 0.3516 | 33.3% |
| 128 | 0.8028 | 0.4511 | 0.3517 | 66.7% |
| 64 | 0.8110 | 0.4524 | 0.3586 | 83.3% |

## 4. Analysis

The original 384-dimensional embeddings achieved the highest similarity gap.

Reducing dimensions decreased the separation between positive and negative sentence pairs.

The 128-dimensional representation achieved approximately the same similarity gap as 256 dimensions while requiring less storage.

The 64-dimensional representation provided the greatest storage reduction but did not preserve the original separation quality.

## 5. Conclusion

The 384-dimensional representation performed best in this preliminary experiment.

The 128-dimensional representation may offer a useful storage-quality trade-off, but further evaluation is required before selecting it.

## 6. Limitations

- The evaluation dataset contains only 16 sentence pairs.
- PCA was fitted on synthetic training sentences.
- The experiment used English sentences only.
- No actual document retrieval benchmark was performed.

Future experiments should use real project document chunks and evaluate retrieval metrics such as Recall@K and MRR.
