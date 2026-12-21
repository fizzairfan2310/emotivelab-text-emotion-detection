# EmotiveLab — Text Emotion Detection

EmotiveLab classifies short English text into **sadness, joy, love, anger, fear, or surprise**. It compares a TF-IDF + Logistic Regression baseline with a fine-tuned DistilBERT classifier, then presents the trained model through an animated Streamlit app.

## App preview

The interface accepts a sentence and shows the leading emotion, all six model scores, and a matching animation. This screenshot shows a Surprise prediction.

![EmotiveLab app showing a Surprise prediction](reports/figures/ui_screenshot.png)

## Results

Both models were evaluated on the same **1,986-message held-out test set**.

| Model | Test accuracy | Test macro F1 |
| --- | ---: | ---: |
| TF-IDF + Logistic Regression | 88.82% | 0.845 |
| Fine-tuned DistilBERT | **92.45%** | **0.883** |

DistilBERT improved accuracy by **3.63 percentage points** and macro F1 by **0.038** over the simple baseline. This is a comparison between two algorithms; it is not a before-and-after score for an untrained DistilBERT classifier. The best DistilBERT checkpoint was selected at **epoch 2** using validation macro F1. Early stopping ended training after epoch 4 and restored that checkpoint.

![Training loss, validation loss and validation macro F1 across epochs](reports/figures/training_curves.png)

### Confusion matrix

The matrix shows correct predictions on the diagonal and class mix-ups elsewhere. On the test set, **40 love messages were predicted as joy**, and **26 fear messages were predicted as surprise**.

![DistilBERT confusion matrix on the held-out test set](reports/figures/confusion_matrix.png)

## How the app uses NLP

```text
User text → DistilBERT tokenizer → pretrained encoder → six-class head
          → six model scores → leading emotion + animation in Streamlit
```

The tokenizer converts text to token IDs. Fine-tuning updates the pretrained encoder weights and the new six-class classification head. The app loads the saved tokenizer and model, computes scores with softmax, and displays all six classes. The displayed scores describe model output; they are not a measure of a person's actual feelings.

## Dataset and method

The project uses the [DAIR.AI Emotion dataset](https://huggingface.co/datasets/dair-ai/emotion), based on the [CARER research](https://aclanthology.org/D18-1404/). Its published split has 16,000 training, 2,000 validation, and 2,000 test messages. After quality checks, the project used **15,999 train**, **1,995 validation**, and **1,986 test** messages.

![Emotion label counts across the train, validation and test splits](reports/figures/class_balance.png)

Notebook 01 checks missing text, duplicate or conflicting labels, split overlap, class balance, and text lengths. DistilBERT uses its matching uncased tokenizer, truncation at 128 tokens, and dynamic batch padding. Negation and punctuation are retained because they can change emotional meaning. The baseline uses TF-IDF word and two-word features instead.

| DistilBERT training setting | Value |
| --- | --- |
| Learning rate | `2e-5` |
| Per-device training batch size | `16` |
| Gradient accumulation | `2` (effective batch size `32` on one GPU) |
| Maximum epochs | `5` |
| Early stopping patience | `2` validation evaluations |
| Checkpoint selection | Validation macro F1 |

The baseline uses scikit-learn Logistic Regression, so no neural-network batch size or learning rate was set for it. Its training configurations are selected in notebook 02.

## Run locally

Use **Python 3.11**. An NVIDIA GPU speeds up fine-tuning; the app can run inference on CPU.

```bash
python -m venv .venv
```

Activate the environment (`.venv\Scripts\Activate.ps1` in Windows PowerShell, or `source .venv/bin/activate` on macOS/Linux), then install dependencies:

```bash
python -m pip install -r requirements.txt
```

Open the notebooks in VS Code or Jupyter and run them in order:

1. `notebooks/01_data_and_preprocessing.ipynb` — download and inspect the dataset.
2. `notebooks/02_baseline.ipynb` — train the TF-IDF baseline.
3. `notebooks/03_finetune_distilbert.ipynb` — fine-tune DistilBERT.
4. `notebooks/04_evaluation.ipynb` — evaluate on the held-out test set.

Notebook 03 downloads the pretrained `distilbert/distilbert-base-uncased` weights on its first run. The trained model is saved to `models/distilbert_emotion/`. **Model weights are not included in this GitHub repository** because they are large; run the notebooks before starting the app.

```bash
python -m streamlit run app.py
```

## Project files

| Path | Purpose |
| --- | --- |
| `notebooks/` | Data preparation, baseline, fine-tuning, and final evaluation |
| `app.py` and `assets/theme.css` | Streamlit interface and emotion animations |
| `reports/metrics/` | Saved evaluation results and training history |
| `reports/figures/` | App screenshot, class balance, training plot, confusion matrix |
| `reports/TEST_PROMPTS.md` | Sample sentences for the app demo |
| `reports/PRESENTATION_SCRIPT.md` | Slide-by-slide speaking script |
| `NLP_Emotion_Detection_Presentation_v6.pptx` | Final project presentation |

## Limitations

The model assigns one label to text that may contain mixed emotions. Love and joy, or fear and surprise, can overlap. Sarcasm, Urdu, and long passages are outside the training focus. This is a text classification demo, not a mental-health assessment.

## References

- [DAIR.AI Emotion dataset](https://huggingface.co/datasets/dair-ai/emotion)
- [Saravia et al., CARER (2018)](https://aclanthology.org/D18-1404/)
- [Sanh et al., DistilBERT (2019)](https://arxiv.org/abs/1910.01108)
- [Pretrained DistilBERT model card](https://huggingface.co/distilbert/distilbert-base-uncased)
