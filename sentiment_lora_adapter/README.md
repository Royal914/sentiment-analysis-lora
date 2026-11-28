---
base_model: distilbert/distilbert-base-uncased
library_name: peft
pipeline_tag: text-classification
tags:
  - sentiment-analysis
  - text-classification
  - lora
  - peft
  - distilbert
  - imdb
---

# Efficient Sentiment Analysis using LoRA

A binary sentiment classification model fine-tuned from DistilBERT using Low-Rank Adaptation (LoRA) and the IMDb movie review dataset.

This model predicts whether a movie review expresses **positive** or **negative** sentiment. It uses parameter-efficient fine-tuning to achieve competitive classification performance while keeping the trained adapter small.

## Model Details

### Model Description

- **Developed by:** Project author
- **Model type:** DistilBERT with LoRA adapters
- **Task:** Binary sentiment classification
- **Language:** English
- **Base model:** `distilbert/distilbert-base-uncased`
- **Fine-tuning method:** LoRA (Low-Rank Adaptation)
- **Framework:** Hugging Face Transformers and PEFT
- **Dataset:** IMDb movie reviews
- **Number of labels:** 2
- **Labels:** NEGATIVE (0), POSITIVE (1)

### Model Architecture

The model uses DistilBERT as its base architecture, with LoRA applied to the attention projection layers:

- Target modules: `q_lin`, `v_lin`
- LoRA rank (r): 32
- LoRA alpha: 64
- LoRA dropout: 0.1
- Modules to save: `pre_classifier`, `classifier`

The classification head is trained alongside the LoRA adapter.

## Intended Uses

### Direct Use

The model can classify English movie reviews and similar text into positive or negative sentiment categories.

### Downstream Use

It can be integrated into:
- Movie review sentiment analysis applications.
- Text classification demonstrations.
- Educational NLP projects.
- Sentiment analysis interfaces built with Gradio.

### Out-of-Scope Use

This model is not intended for:
- Medical, legal, or financial decision-making.
- Detecting emotions beyond positive and negative sentiment.
- Reliable sentiment classification in languages other than English.
- Making decisions about individuals based on their opinions.

## Bias, Risks, and Limitations

- The model was trained on IMDb movie reviews and may not generalize equally well to other text domains.
- It may struggle with sarcasm, irony, mixed sentiment, and ambiguous language.
- Its predictions may reflect biases present in the training dataset.
- It performs binary classification and cannot represent the full range of human emotions.
- Performance may vary on short texts, social media posts, and languages other than English.

### Recommendations

Use the model as an experimental NLP tool. Review predictions in context and avoid treating confidence scores as guarantees of correctness.

## How to Get Started

Install the required libraries:

```bash
pip install torch transformers peft
```

Load the base model and adapter:

```python
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from peft import PeftModel

BASE_MODEL = "distilbert/distilbert-base-uncased"

ADAPTER_PATH = "./sentiment_lora_adapter"

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)

base_model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL,
    num_labels=2,
    id2label={0: "NEGATIVE", 1: "POSITIVE"},
    label2id={"NEGATIVE": 0, "POSITIVE": 1}
)

model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

text = "This movie was absolutely wonderful and entertaining!"

inputs = tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    padding=True,
    max_length=256
)

with torch.no_grad():
    outputs = model(**inputs)
    probabilities = torch.softmax(outputs.logits, dim=-1)
    prediction = torch.argmax(probabilities, dim=-1).item()

print("Sentiment:", model.config.id2label[prediction])
print("Confidence:", round(probabilities[0][prediction].item() * 100, 2), "%")
```

**Note:** The adapter requires the original DistilBERT base model. The adapter files alone are not a standalone model.

## Training Details

### Training Data

The model was trained using the [IMDb Movie Reviews dataset](https://huggingface.co/datasets/stanfordnlp/imdb).

The dataset contains movie reviews labeled as positive or negative.

Dataset sampling and splitting:

| Dataset | Samples |
|---|---:|
| Training | 4,500 |
| Validation | 500 |
| Testing | 5,000 |
| Total | 10,000 |

The training and validation sets were sampled from the original IMDb training split. The test set was sampled separately from the original IMDb test split.

### Preprocessing

- Tokenizer: DistilBERT tokenizer
- Maximum sequence length: 256
- Padding: Maximum-length padding
- Truncation: Enabled
- Labels: 0 = Negative, 1 = Positive

### Training Hyperparameters

| Hyperparameter | Value |
|---|---:|
| Learning rate | 2e-4 |
| LoRA rank | 32 |
| LoRA alpha | 64 |
| LoRA dropout | 0.1 |
| Batch size | 8 |
| Number of epochs | 3 |
| Weight decay | 0.01 |
| Random seed | 42 |
| Best checkpoint | Epoch 2 |

The best checkpoint was selected using validation F1 score.

## Evaluation

### Testing Data and Metrics

Evaluation was performed on 5,000 held-out IMDb test samples.

The following metrics were used:

- **Accuracy:** Overall proportion of correct predictions.
- **Precision:** Proportion of positive predictions that were correct.
- **Recall:** Proportion of actual positive examples correctly identified.
- **F1 Score:** Harmonic mean of precision and recall.
- **Loss:** Cross-entropy evaluation loss.

### Final Test Results

| Metric | Result |
|---|---:|
| Accuracy | **88.42%** |
| Precision | **87.42%** |
| Recall | **89.82%** |
| F1 Score | **88.60%** |
| Test Loss | **0.2926** |

### Summary

The tuned LoRA model achieved 88.42% accuracy and an F1 score of 88.60% on the held-out test set.

The trained adapter occupies approximately 4.51 MB, making it substantially smaller than storing the complete fine-tuned model weights.

These results demonstrate the usefulness of parameter-efficient fine-tuning for binary sentiment classification.

## Adapter Size

| Component | Size |
|---|---:|
| LoRA adapter weights | 4.51 MB |
| Full fine-tuned model weights (previously measured) | 255.43 MB |

The adapter weights are approximately 98.2% smaller than the full fine-tuned model weights.

**Important:** The base DistilBERT model must still be downloaded when loading the adapter. The adapter size is not the total deployment size.

## Technical Specifications

### Compute Infrastructure

- **Hardware:** NVIDIA Tesla T4 GPU
- **Environment:** Google Colab
- **Training framework:** PyTorch
- **Model framework:** Hugging Face Transformers
- **Parameter-efficient fine-tuning:** PEFT

### Software Versions

- Python: 3.13.16
- PyTorch: 2.14.1+cu130
- Transformers: 5.22.1
- PEFT: 0.21.2
- Datasets: 4.8.5
- Accelerate: 1.15.0
- Tokenizers: 0.23.3

## Repository Contents

The project repository includes:

- Training and evaluation notebook.
- Project report.
- Project documentation.
- Gradio demo screenshot.
- Trained LoRA adapter files.

## Acknowledgements

- [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Hugging Face PEFT](https://huggingface.co/docs/peft)
- [IMDb Dataset](https://huggingface.co/datasets/stanfordnlp/imdb)

## License

The licensing terms of the base model and dataset apply. Check their respective model and dataset cards before redistribution or commercial use.

## Framework Versions

- PEFT: 0.21.2
- Transformers: 5.22.1
- PyTorch: 2.14.1+cu130
