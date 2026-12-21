# PPT content: Text Emotion Detection

Use the sections in this order. The model results below come from the saved notebook outputs.

## 1. Introduction

**Slide title:** Text Emotion Detection with Fine-Tuned DistilBERT

- The app predicts the emotion expressed in a short English message.
- Six labels: sadness, joy, love, anger, fear, surprise.
- The Streamlit interface shows the leading emotion and all six model scores.

**What to say:** “Our app uses NLP to interpret patterns in text. It predicts a label; it does not know someone's actual feelings.”

## 2. Literature Review

**Slide title:** Research behind the dataset and model

- Saravia et al. (2018), *CARER*, studied emotion recognition from text and is the research source for this dataset.
- Sanh et al. (2019), *DistilBERT*, introduced a smaller pretrained transformer for language understanding.
- We adapt the pretrained model to six emotion classes and compare it with a simple baseline.

## 3. Problem Statement

**Slide title:** Can transfer learning improve six-class emotion detection?

- Input: one short English message.
- Output: one of six emotion labels.
- Research question: Does fine-tuned DistilBERT outperform a TF-IDF and Logistic Regression baseline on the same held-out test set?
- Challenge: emotion cues can be subtle, ambiguous, or shared across classes.

## 4. Methodology

**Slide title:** From dataset to tested application

1. Inspect and clean text; check missing values, duplicates, and split overlap.
2. Train a TF-IDF + Logistic Regression baseline.
3. Load pretrained DistilBERT weights and add a new six-class classification head.
4. Tokenize with the matching tokenizer; truncate at 128 tokens and pad batches dynamically.
5. Fine-tune with AdamW and cross-entropy loss. Select the best checkpoint using validation macro F1.
6. Stop after two validation epochs without macro F1 improvement.
7. Evaluate once on the held-out test set and serve the saved model in Streamlit.

**Weights explanation:** “Old weights are the pretrained DistilBERT encoder. New weights are the classification head. Fine-tuning updates both. We do not arithmetically add weight files.”

**Preprocessing explanation:** “We keep punctuation and words such as ‘not’, because they can change emotion. DistilBERT uses its pretrained tokenizer rather than stemming or stopword removal.”

## 5. Dataset Details

**Slide title:** DAIR.AI Emotion dataset

| Split | Published size | After quality checks |
|---|---:|---:|
| Training | 16,000 | 15,999 |
| Validation | 2,000 | 1,995 |
| Test | 2,000 | 1,986 |

- Source: [DAIR.AI emotion dataset card](https://huggingface.co/datasets/dair-ai/emotion), split configuration.
- Text type: short English messages.
- Labels: sadness, joy, love, anger, fear, surprise.
- Checks: blank text, normalized whitespace, repeated text, conflicting labels, and overlap across splits.
- Exact duplicates and split overlaps were removed. Some identical text with different labels remains as documented annotation ambiguity.

**Suggested visual:** reports/figures/class_balance.png.

## 6. Results

**Slide title:** Fine-tuned DistilBERT improved test performance

| Model | Test accuracy | Test macro F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 88.82% | 0.845 |
| Fine-tuned DistilBERT | **92.45%** | **0.883** |

- Test set: 1,986 examples after preprocessing.
- Macro F1 gives each emotion equal weight.
- Best validation macro F1: **0.915 at epoch 2**. Epochs 3 and 4 did not improve it, so early stopping ended training after epoch 4 and restored the best checkpoint.
- Training loss kept falling; stopping was based on validation macro F1.
- Error analysis: Love recall was about 0.72, so some love messages were assigned another label. Surprise precision was about 0.67, so some predicted surprise messages belonged to a different class. Discuss these limitations alongside the aggregate result.

**Suggested visuals:** reports/figures/training_curves.png and reports/figures/confusion_matrix.png.

**What to say:** “Test macro F1 improved by about 0.038 points over the baseline. Performance is measured only on this short English text dataset.”

## 7. References

1. DAIR.AI. [Emotion dataset card](https://huggingface.co/datasets/dair-ai/emotion).
2. Saravia, E., Liu, H.-C. T., Huang, Y.-H., Wu, J., & Chen, Y.-S. (2018). [CARER: Contextualized Affect Representations for Emotion Recognition](https://aclanthology.org/D18-1404/). EMNLP.
3. Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). [DistilBERT: A distilled version of BERT](https://arxiv.org/abs/1910.01108).
4. Project outputs: reports/metrics/test_results.json and reports/metrics/training_history.csv.

## Short project explanation

“We built an English text emotion detector. We cleaned and researched a six-class emotion dataset, trained a TF-IDF baseline, then fine-tuned pretrained DistilBERT with a new classification head. We used validation macro F1 and early stopping to select the model. On the held-out test set, DistilBERT reached 92.45% accuracy and 0.883 macro F1. The Streamlit app shows the predicted emotion and scores for all six classes.”
