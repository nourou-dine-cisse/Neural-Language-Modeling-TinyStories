# Neural Language Modeling

## Introduction

Nowadays, most neural language models are transformer-based which works pretty well. But in this lab, the goal is to investigate **How Small Can Language Models Be and Still
Speak Coherent English?**

In order to answer that question , I built and compared two neural language model architecture: a neural n-gram model based on an MLP with contexte size of 2 and 4 and an autoregressive model based on an LSTM with and witout dropout (word dropout and variational dropout). Both archtectures learn to predict the next word, but they use different amounts of context. The n-gram model uses a fixed number of previous words (2 and 4), while the LSTM processes a sequence and keeps a hidden representation of the preceding words which in theory keep every already processed token in the given sequence.

I compared the models using perplexity and greedy text generation. The experiments use the TinyStories dataset, which contains short child stories written in English.

## Dataset and splits

The TinyStories dataset from Hugging Face is used for this experiment. Following the assignment, I shuffled the original training split with a seed of 42 for reproductiblity and selected the first 5,000 stories as the test set, the following 100,000 stories for training and finally selected 5,000 stories from the original validation split for validation for the hole project.

| Split      | Number of stories |
| ---------- | ----------------: |
| Training   |           100,000 |
| Validation |             5,000 |
| Test       |             5,000 |

## Text preprocessing

First, the text is tokenized on white space while preserving the cases and punctuation, so capitalization and punctuation can remain attached to words. For example.

### How did I construct the vocabulary?

To construct the vocabulary, I collected all the unique tokens from the training stories and assigned each token an integer ID.

### Why do I need special tokens?

Special tokens are used for various reasons. The four special tokens used in this experimnt are:

- `<BOS>` which marks the beginning of a sequence and can be repeated to fill the first n-gram contexts.
- `<EOS>` which marks the end of a story and is a prediction target. It also help stop the generation during inference.
- `<PAD>` which allow us to pad shorter sequence in an LSTM minibatch to reach the maximum sequence length hence, all sequences would have the same length.
- `<UNK>` represents the words that are not encountered in outside the training vocabulary. It also help us mask random words with droput for the LSTM models.

### Why did I build the vocabulary using only the training data?

Using validation or test text while building the vocabulary would allow information from those splits into the training setup and that would lead to data leakage.

### What is the vocabulary size?

The training text contains 17,485,926 tokens and 78,253 unique word tokens which make up the vocabulary alongside the four special tokens therefor the vocabulary contains 78,257 IDs.

## Perplexity

### How did I evaluate next-word prediction?

Perplexity measures how well a model predicts the next word. I compute it over all predicted tokens, rather than averaging the perplexity of each story:

The formula is the following:

$$
\mathrm{PPL} = \exp\left(-\frac{1}{N}\sum_{i=1}^{N}\log P(w_i \mid w_{<i})\right)
$$

Here, \(N\) is the number of target tokens. Padding tokens are excluded. A lower perplexity means a better model and that the model assigns higher probability to the correct next words.

I report training, validation, and test perplexity for all five models. Evaluating the 100,000-story training split was estimated to take about 100 × 20 minutes (approximately 33 hours and 20 minutes), but the full training-set evaluation was ultimately completed.

## Neural n-gram models

Given the prompt: "Once upon a time", both n-gram models keep predicting a single word for a fixed number predicting words. I tested a context of size 2 and 4. At the start of a story, repeated `<BOS>` tokens fill the context window. Each context word is mapped to a 100-dimensional embedding; the embeddings are concatenated, passed through a 128-dimensional hidden layer with ReLU and dropout, and projected to scores over the vocabulary. The n-gram model uses a dropout probability of 0.2.

### How does increasing the context size affect performance?

I tested context sizes 2 and 4. Context 2 reached a test perplexity of \(1.2691 \times 10^{14}\), while context 4 reached \(1.1180 \times 10^{14}\). Context 4 was lower by about 11.9%, but both values are extremely high, so neither n-gram model predicted the test stories well.

### What are the limitations of a fixed-size context window?

The n-gram model cannot directly use words that fall outside its context window which make miss longer relationships in a story even when those words would help in the next word prediction.

### What happens when the context size becomes very large?

A larger context increases the size of the model's hidden layer and can make training computationally more expensive. Many long word combinations may also occur too rarely for the model to learn reliable predictions. Given that I only tested sizes 2 and 4, I cannot draw a conclusion about much larger contexts from these experiments but I assume that it may help make the model better with a lower perplexity.

### What are the advantages and disadvantages of an n-gram model compared with a recurrent model?

The n-gram model is simpler and uses a fixed-size input, but it cannot use information outside its context window. In our experiment, the n-gram model is totally useless. The LSTM processes words recurrently and can theoretically use information from farther back in the story, but it is more computationally expensive and harder to train.

### N-gram results

| Model             |       Training perplexity |     Validation perplexity |           Test perplexity |
| ----------------- | ------------------------: | ------------------------: | ------------------------: |
| N-gram, context 2 | \(1.2461 \times 10^{14}\) | \(1.2569 \times 10^{14}\) | \(1.2691 \times 10^{14}\) |
| N-gram, context 4 | \(1.1063 \times 10^{14}\) | \(1.1071 \times 10^{14}\) | \(1.1180 \times 10^{14}\) |

**Observation:** Context size 4 had a lower training, validation, and test perplexity than context size 2, however both n-gram perplexity scores remain extremely high, and each model's validation and test perplexities differ by less than 1%.

## Autoregressive LSTM models

Unlike the n-gram model, the LSTM processes a complete story as a sequence and produces a prediction at each position.

### How did I construct the LSTM input and target sequences?

I constructed the sequences by making the input sequence begins with `<BOS>` and the target sequence shifted by one word and ending with `<EOS>`, so each target is the next word the model should predict.

### How did I construct minibatches, and why is padding needed?

Stories have different lengths, so I used a PyTorch `DataLoader` with a batch size of 16 for the LSTMs,shuffled the training data but not the validation or test data then collate function truncates sequences to 300 tokens for cheaper computation (given that the mean story length is rouhly 250 tokens) and pads each batch to its longest sequence. Padding lets the sequences fit into a rectangular tensor; `<PAD>` targets are ignored by the loss function.

### What are the tensor dimensions in the LSTM?

For batch size \(B\), sequence length \(T\), and vocabulary size \(V=78{,}257\), the input IDs and targets have shape \((B,T)\). The embeddings have shape \((B,T,100)\), the LSTM outputs have shape \((B,T,128)\), and the output logits have shape \((B,T,V)\). The targets contain the next-word IDs at each position.

For the n-gram model, the input IDs have shape \((B,C)\), where \(C\) is 2 or 4. Their embeddings have shape \((B,C,100)\) and are flattened to \((B,100C)\) before the hidden layer. The hidden output has shape \((B,128)\), the logits have shape \((B,V)\), and each context has one target word, giving targets of shape \((B)\).

### How did I compute the LSTM loss?

The output logits have one vocabulary score for each sequence position. I reshape the logits and targets for cross-entropy, and use `<PAD>` as the ignored target so that tpadded positions do not contribute to the loss.

I trained three LSTM configurations:

1. **Baseline:** no additional dropout.
2. **Word dropout:** during training, some input words are replaced by `<UNK>` with probability 0.1. Special tokens are not replaced, and the targets remain unchanged.
3. **Variational dropout:** dropout with probability 0.1 is applied to the input embeddings and LSTM outputs, using a mask shared across all time steps and it performed remarquably well.

In all cases, `<PAD>` positions are excluded from the cross-entropy loss. The hidden state is not carried from one story to another; each story is processed independently.

## Text generation

I used greedy decoding with the prompt **“Once upon a time”**, generating up to 50 words or stopping when the model predicts `<EOS>`. Greedy decoding selects the most probable next word at each step. This makes generation simple to compare, although it can lead to repetition as we observed.

| Model                         | Generated text                                                                             |
| ----------------------------- | ------------------------------------------------------------------------------------------ |
| N-gram, context 2             | `Once upon a time landed. landed. landed. ...`                                             |
| N-gram, context 4             | `Once upon a time sauce." sauce." sauce." ...`                                             |
| LSTM baseline                 | `Once upon a time grapes, Feeling bite? guards, purchase, libraries. Sack. ghost, ...`     |
| LSTM with word dropout        | `Once upon a time dinged. "Sneak ladles drippiest ho. Co-pilot 'singing'. Today`           |
| LSTM with variational dropout | `Once upon a time there was a little girl named Lily. She loved to play with her toys ...` |

The repeated tails of the n-gram examples are shortened here for readability. The LSTM samples are also shortened where they exceed the table width.

### Are the generated sentences grammatically correct?

The two n-gram models repeat a single word, and the baseline and word-dropout LSTMs produce incoherent word sequences. The variational-dropout LSTM is more grammatical, although its sample still repeats phrases and contains an odd detail: the dog is also named Lily (why not :) but a single epoch training the result is pretty impressive.

"I trained a decoder on the same dataset on the NLP Today course and the model's stories were roughly the same as the The variational-dropout LSTM one but richer."

### Do the models produce coherent stories?

The n-gram models and the first two LSTMs do not produce coherent stories in these samples. The variational-dropout LSTM produces the most coherent beginning, but the story is sometimes repetitive

### Do the models repeat words or phrases?

Yes. The n-gram models repeat `landed` or `sauce`; the variational-dropout LSTM repeats phrases such as “They were very excited.” The other LSTM samples are not coherent enough to show useful story-level repetition.

### How does context size influence the generated text?

Changing the n-gram context from 2 to 4 did not remove the repeated-word behavior. Context size 4 had a somewhat lower test perplexity, but both generated samples remained repetitive.

### What are the differences between n-gram and LSTM generations?

The n-gram generations are more repetitive because each prediction only uses a short fixed context. The LSTM generations are more varied because the model processes the sequence, although the baseline and word-dropout versions still produce incoherent fragments in my current run.

## Comparison of model architectures

### What information does each model use to predict the next word?

The n-gram model uses the last \(C\) words, where \(C\) is its context size. The LSTM uses the words seen so far and summarizes their context in its hidden state.

### What is the main difference between fixed-context and recurrent language models?

The n-gram model always receives a fixed number of previous words. The LSTM reads words one by one and updates its hidden state at each time step.

### Which model can theoretically incorporate more distant words?

The LSTM can theoretically use information from much earlier words in the sequence. In practice, how much useful information it keeps depends on what it learns.

### What are the advantages and disadvantages of each architecture?

The n-gram model is simpler and has a fixed-size input, but it cannot use context outside its window. The LSTM can model longer dependencies, but it is more computationally expensive and harder to train.

### Hyperparameters

For computational convenience, I used an embedding dimension of 100 and a hidden dimension of 128. I tested context sizes 2 and 4 for the n-gram models. The learning rate was 0.001. The n-gram batch size was 32, while the LSTM batch size was 16 because sequence batches require more memory. I trained each model for one epoch.

The n-gram models use dropout probability 0.2. The word-dropout LSTM and variational-dropout LSTM use probability 0.1; the baseline has no additional dropout. I kept most settings fixed to make the experiments manageable. Because I trained for only one epoch and tested a limited number of configurations, the results do not show the effect of every possible hyperparameter choice.

### Which hyperparameters had the largest influence on performance?

The clearest difference in this run was between the LSTM variants: the variational-dropout model had much lower test perplexity than the baseline and word-dropout models. Context size 4 was slightly better than context size 2, but both n-gram scores remained very high. Since I trained for only one epoch, these are observations from this run rather than general conclusions. Overall the hyperparameter that influences the performence the most is the dropout.

## Performance comparison

| Model                         |       Training perplexity |     Validation perplexity |           Test perplexity |
| ----------------------------- | ------------------------: | ------------------------: | ------------------------: |
| N-gram, context 2             | \(1.2461 \times 10^{14}\) | \(1.2569 \times 10^{14}\) | \(1.2691 \times 10^{14}\) |
| N-gram, context 4             | \(1.1063 \times 10^{14}\) | \(1.1071 \times 10^{14}\) | \(1.1180 \times 10^{14}\) |
| LSTM baseline                 |  \(1.8706 \times 10^{7}\) |  \(1.8865 \times 10^{7}\) |  \(1.8966 \times 10^{7}\) |
| LSTM with word dropout        |  \(2.3708 \times 10^{7}\) |  \(2.3820 \times 10^{7}\) |  \(2.3700 \times 10^{7}\) |
| LSTM with variational dropout |               \(41.1270\) |               \(42.1391\) |               \(42.5660\) |

### How did the models compare using training, validation, and test perplexity?

The variational-dropout LSTM had the lowest training, validation, and test perplexities (41.1270, 42.1391, and 42.5660). Across all five models, validation perplexity is 0.08%–2.46% higher than training perplexity, while test perplexity ranges from 0.03% lower to 3.50% higher. The train, validation, and test scores are therefore close, with no large split-specific gap in this run. The word-dropout LSTM is the only model whose validation perplexity is higher than its test perplexity (Both are unseen data by the model with 5000 samples). These results are from one training epoch (due to computational constraint) and should be interpreted as observations from this run.

## Computational cost

The common tokenization, vocabulary, and token-ID preparation was reused. The preparation times below include that common work plus the model-specific dataset preparation for each configuration. Each model was trained for one epoch, so its total training time equals its time per epoch. The n-gram training times are approximate. Evaluation times are reported separately for the validation and test splits.

The training duration is the elapsed time for the training call, which also includes the validation-loss pass performed at the end of the epoch.

| Model                         | Epochs | Training time per epoch |    Total training time | Validation evaluation time |     Test evaluation time |
| ----------------------------- | -----: | ----------------------: | ---------------------: | -------------------------: | -----------------------: |
| N-gram, context 2             |      1 |   ≈5,400 s (1 h 30 min) |  ≈5,400 s (1 h 30 min) |      155.47 s (2 min 35 s) |    135.55 s (2 min 16 s) |
| N-gram, context 4             |      1 |   ≈6,000 s (1 h 40 min) |  ≈6,000 s (1 h 40 min) |      154.18 s (2 min 34 s) |    134.33 s (2 min 14 s) |
| LSTM baseline                 |      1 |  881.92 s (14 min 42 s) | 881.92 s (14 min 42 s) |   1,411.69 s (23 min 32 s) |  1,564.70 s (26 min 5 s) |
| LSTM with word dropout        |      1 |  880.69 s (14 min 41 s) | 880.69 s (14 min 41 s) |   1,510.58 s (25 min 11 s) | 2,181.50 s (36 min 22 s) |
| LSTM with variational dropout |      1 |  874.52 s (14 min 35 s) | 874.52 s (14 min 35 s) |   1,078.14 s (17 min 58 s) | 1,811.65 s (30 min 12 s) |

| Model             |    Data preparation time |
| ----------------- | -----------------------: |
| N-gram, context 2 |  1,148.48 s (19 min 8 s) |
| N-gram, context 4 |  1,146.21 s (19 min 6 s) |
| LSTM models       | 1,103.27 s (18 min 23 s) |

- Total training time for all five models: **about 14,037 s (3 h 54 min)**, including the approximate n-gram times.
- Hardware: **training was performed on a Google Colab T4 GPU**

### What were the preprocessing, training, and evaluation times?

The per-configuration data preparation took about 18–19 minutes. Each model was trained for one epoch. The n-gram training runs took approximately 1 hour 30 minutes and 1 hour 40 minutes, while each LSTM run took about 15 minutes. Validation evaluation took about 2 minutes 34 seconds per n-gram model and 18–25 minutes per LSTM model. Test evaluation took about 2 minutes per n-gram model and 26–36 minutes per LSTM model. The five training runs took about 3 hours and 54 minutes in total.

The n-gram runs took substantially longer than the LSTM runs in this setup. The n-gram models create a training example for each context-target pair, producing a very large number of examples. The LSTMs process batches of complete, truncated stories, with padding and a smaller batch size. Test evaluation was also costly for the LSTMs because each sequence position produces scores over the full 78,257-token vocabulary.

## Limitations and next steps

The experiments are limited to one training epoch and two n-gram context sizes. This was a computational choice, but it may prevent the models from learning enough to reach their best performance. Whitespace tokenization also leaves punctuation attached to words and preserves capitalization, which increases the number of distinct word forms. Greedy decoding always chooses the most probable next word and can therefore produce repetitive text.

The vocabulary is created by iterating over a Python set. For reproducible model loading across separate environments, the word-to-ID mapping should be saved with each checkpoint and reused during evaluation and generation. A next step would be to train for more epochs, test additional context sizes, experiment with the other hyperparameters and compare greedy decoding with a sampling method.

## Conclusion

In this lab, I implemented neural n-gram models with context sizes 2 and 4, and three LSTM dropout configurations. The variational-dropout LSTM achieved the lowest measured test perplexity (42.5660) and produced the most coherent sample, although it still repeated phrases on our exemple. The n-gram models repeated single words, and the baseline and word-dropout LSTMs generated incoherent text. The n-gram test perplexities remained extremely high, even though context size 4 performed slightly better than context size 2. Training perplexities were computed for all five models and were close to their validation and test results. All models were trained for only one epoch, therefor the results should not be treated as a statistical evidence nevertheless we can confidently claim that The variational-dropout LSTM is most promessing model overall.

## References

- Eldan, R. and Li, Y. (2023). _TinyStories: How Small Can Language Models Be and Still Speak Coherent English?_ [arXiv:2305.07759](https://arxiv.org/abs/2305.07759).
