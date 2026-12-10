# GNN Research

This project compares two ways of building text graphs for Graph Attention Networks (GATs). The task is to classify English tweets from Sentiment140 as positive or negative. An LSTM serves as the baseline.

## Approach

- **Syntactic GAT** connects words using syntactic dependencies identified by spaCy.
- **Semantic GAT** connects tokens based on the cosine similarity of their BERT embeddings.

## Test results on Sentiment140

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| LSTM | 80.88% | 0.8088 |
| Syntactic GAT | 79.14% | 0.7907 |
| **Semantic GAT** | **82.92%** | **0.8291** |

The semantic GAT achieved the highest test accuracy, outperforming the LSTM baseline by 2.04 percentage points.

## Repository structure

- [`data_work/`](data_work/) — data preprocessing and train, validation, and test splits.
- [`models/`](models/) — notebooks for GAT, LSTM, and R-GCN experiments.
- [`inference/`](inference/) — FastText-based inference scripts for Russian-language texts.
- [Project presentation](GNN-Research-Presentation.pdf) — an overview of the research and experiments.

**Tech stack:** Python, PyTorch, PyTorch Geometric, Hugging Face Transformers, and spaCy.