# Viva guide — Text Emotion Detection

## How do you use NLP in the app?

The app accepts English text. The DistilBERT tokenizer converts it into token IDs and an attention mask. A pretrained DistilBERT encoder turns those tokens into contextual representations. A new classification head produces six scores; softmax converts them into displayed probabilities. We fine-tuned the pretrained encoder and new head on the emotion dataset.

## What do “old weights” and “new weights” mean?

The pretrained encoder begins with weights learned before this project. The classification head begins with newly initialized weights. Fine-tuning updates the weights using our labeled emotion examples. We do not add weight files arithmetically.

## Which algorithm did you use?

Main model: DistilBERT transformer with a six-class classification head, optimized with AdamW and cross-entropy loss. Comparison baseline: TF-IDF features with multinomial Logistic Regression. The baseline helps show whether the transformer adds value on the same test set.

## How did you preprocess the text?

We removed blank rows, normalized repeated whitespace, checked duplicate text and overlap between splits, and preserved the original train/validation/test separation. The baseline uses word and two-word TF-IDF features. DistilBERT uses its matching tokenizer, truncation at 128 tokens, and dynamic padding. We did not stem words or remove stopwords, because words such as “not” can change emotion.

## Why these evaluation metrics?

Accuracy shows the overall share of correct predictions. Macro F1 averages F1 equally across the six emotions, so common classes do not dominate. Per-class precision/recall and the confusion matrix show which emotions the model confuses. The test set was held out until model selection finished.

## Overfitting, underfitting, and early stopping

Overfitting means training performance improves while validation performance worsens. Underfitting means both remain poor. We saved training and validation history and used early stopping with patience 2 on validation macro F1. The best validation checkpoint is loaded before final test evaluation.

## Honest limitations

The dataset consists of short English messages. The model may misread sarcasm, ambiguity, mixed emotions, long text, or other languages. A predicted label is not a clinical assessment of someone's feelings.
