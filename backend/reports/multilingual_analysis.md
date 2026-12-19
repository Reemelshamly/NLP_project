
# Multilingual Embedding Evaluation

## Objective

Compare three sentence embedding models across English,
Arabic, and cross-language semantic similarity tasks.

## Models

1. all-MiniLM-L6-v2
2. paraphrase-multilingual-MiniLM-L12-v2
3. multilingual-e5-small

## Results

| Model | English Gap | Arabic Gap | Cross-language Gap |
|---|---:|---:|---:|
| Multilingual MiniLM | 0.7246 | 0.7865 | 0.9341 |
| MiniLM | 0.5975 | 0.0986 | -0.0059 |
| Multilingual E5 | 0.1470 | 0.0991 | 0.1465 |

## Analysis

Multilingual MiniLM achieved the highest similarity
gap in all three evaluation categories.

MiniLM performed reasonably well in English but showed
weak Arabic and cross-language performance.

Multilingual E5 produced relatively high positive
similarities, but also high negative similarities,
resulting in smaller similarity gaps.

## Preliminary Conclusion

Multilingual MiniLM is the strongest candidate among
the three models for multilingual semantic similarity
in this experiment.

## Limitations

- Small evaluation dataset.
- Only a limited number of sentence pairs.
- No large-scale retrieval benchmark.
- Cross-language retrieval direction has not been
  independently evaluated.
- Results require validation on real project documents.

## Future Work

- Test English-to-Arabic retrieval.
- Test Arabic-to-English retrieval.
- Evaluate Recall@K and MRR.
- Expand the Arabic evaluation dataset.
- Investigate E5 query and passage configuration.


## Cross-Language Retrieval Evaluation

### Model

sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

### Dataset

- 6 English-Arabic matching pairs.
- 3 irrelevant Arabic documents.
- 3 irrelevant English documents.
- Both English-to-Arabic and Arabic-to-English retrieval directions tested.

### Results

| Metric | English-to-Arabic | Arabic-to-English |
|---|---:|---:|
| Recall@1 | 1.0000 | 1.0000 |
| Recall@3 | 1.0000 | 1.0000 |
| MRR | 1.0000 | 1.0000 |
| Average correct rank | 1.00 | 1.00 |

### Interpretation

The multilingual MiniLM model retrieved all six relevant
documents at rank 1 in both retrieval directions.

These results support its use as a candidate multilingual
embedding model.

### Limitations

- The retrieval dataset is small and controlled.
- Only three distractor documents were used per direction.
- Real-world document retrieval has not yet been evaluated.
- Larger datasets and more challenging negative documents
  are needed to validate generalization.
