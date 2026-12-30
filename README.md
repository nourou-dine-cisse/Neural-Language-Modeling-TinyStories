# Neural Language Modeling on TinyStories (N-Gram MLP vs. Regularized LSTMs)

**Author:** Mouhamed Nourou Dine Cisse (ENSIIE & M2IA, Université Paris-Saclay)
**Course:** Deep Learning for NLP (Lab 2, 2026)

Empirical study investigating how small neural language models behave on **TinyStories** (100,000 training stories, 5,000 validation, 5,000 test; 17.49M training tokens; 78,257-ID vocabulary), comparing fixed-context neural n-gram MLPs against autoregressive LSTMs with different dropout strategies.

## Architectures Compared
- **Neural N-Gram MLPs (Context 2 & Context 4):** 100-dim token embeddings concatenated into a 128-dim ReLU hidden layer (`dropout = 0.2`).
- **Autoregressive LSTM (Baseline):** Full-sequence next-token prediction with `<PAD>`-masked cross-entropy loss.
- **LSTM with Word Dropout (`p = 0.1`):** Stochastic input token masking with `<UNK>` during training.
- **LSTM with Variational Dropout (`p = 0.1`):** Shared temporal dropout mask across sequence time steps on embeddings and LSTM outputs.

## Key Results (Corpus-Level Perplexity, 1 Epoch)

| Model | Train PPL | Val PPL | Test PPL |
| :--- | ---: | ---: | ---: |
| N-Gram MLP (Context 2) | 1.2461e14 | 1.2569e14 | 1.2691e14 |
| N-Gram MLP (Context 4) | 1.1063e14 | 1.1071e14 | 1.1180e14 |
| LSTM Baseline | 1.8706e7 | 1.8865e7 | 1.8966e7 |
| LSTM + Word Dropout | 2.3708e7 | 2.3820e7 | 2.3700e7 |
| **LSTM + Variational Dropout** | **41.1270** | **42.1391** | **42.5660** |

- **Key Finding:** Applying variational dropout stabilizes recurrent next-token optimization, dropping test perplexity to **42.57** and producing coherent, grammatical English continuations from `"Once upon a time"` after a single epoch.

## Repository Contents
- `Lab_2_Mouhamed_Cisse/Code_Lab_2_Mouhamed_Cisse.ipynb`: Full PyTorch training, perplexity evaluation, and greedy generation notebook.
- `Lab_2_Mouhamed_Cisse/Report_Lab_2.pdf` & `Report_Lab_2.md`: Detailed comparative report and qualitative generation analysis.
