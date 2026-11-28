# Efficient Sentiment Analysis using LoRA

An NLP project that uses **DistilBERT and Low-Rank Adaptation (LoRA)** for binary sentiment classification on the IMDb movie review dataset.

The project explores parameter-efficient fine-tuning and compares three approaches:

- Original LoRA fine-tuning
- Full model fine-tuning
- Hyperparameter-tuned LoRA fine-tuning

## Key Results

| Metric | Tuned LoRA |
|---|---:|
| Accuracy | **88.42%** |
| Precision | 87.42% |
| Recall | 89.82% |
| F1 Score | **88.60%** |
| Adapter Size | 4.51 MB |

The trained LoRA adapter is approximately 98.2% smaller than the previously measured full fine-tuned model weights.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face PEFT
- DistilBERT
- IMDb Dataset
- Google Colab
- Gradio

## Dataset

The project uses the [IMDb Movie Reviews Dataset](https://huggingface.co/datasets/stanfordnlp/imdb), containing positive and negative movie reviews.

A sampled subset was used:
- Training: 4,500 reviews
- Validation: 500 reviews
- Testing: 5,000 reviews

## Project Report

For the complete methodology, experiments, model comparison, and limitations, see [PROJECT_REPORT.md](PROJECT_REPORT.md).

## Notebook

The complete training and evaluation workflow is available in [sentiment_analysis_lora.ipynb](sentiment_analysis_lora.ipynb).

## Trained Adapter

The trained LoRA adapter and its model card are available in the [`sentiment_lora_adapter`](sentiment_lora_adapter/) folder.

The adapter requires the original DistilBERT base model for inference.


## Final Results

The tuned LoRA model was evaluated on a held-out test set of 5,000 IMDb movie reviews.

| Metric | Original LoRA | Full Fine-tuning | Tuned LoRA |
|---|---:|---:|---:|
| Accuracy | 87.24% | 88.18% | **88.42%** |
| Precision | 86.15% | 86.45% | **87.42%** |
| Recall | 88.83% | **90.62%** | 89.82% |
| F1-score | 87.47% | 88.49% | **88.60%** |
| Test loss | 0.3077 | 0.2990 | **0.2926** |

### Best LoRA Configuration

| Parameter | Value |
|---|---|
| Base model | DistilBERT |
| LoRA rank | 32 |
| LoRA alpha | 64 |
| LoRA dropout | 0.1 |
| Learning rate | 2e-4 |
| Training epochs | 3 |
| Best checkpoint | Epoch 2 |
| Batch size | 8 |
| Target modules | q_lin, v_lin |

### Model Size

- Tuned LoRA adapter: approximately 4.51 MB
- Full fine-tuned model weights: approximately 255.43 MB
- Adapter size reduction: approximately 98.2%

**Note:** The LoRA adapter requires the original DistilBERT base model for inference.

## Key Findings

- Hyperparameter tuning improved test accuracy from 87.24% to 88.42%.
- The tuned LoRA model achieved an F1-score of 88.60%.
- Full fine-tuning achieved the highest recall at 90.62%.
- The tuned LoRA adapter is substantially smaller than the full model weights.
- Validation monitoring helped select the epoch 2 checkpoint rather than the final epoch 3 checkpoint.

## Conclusion

The project demonstrates that LoRA can achieve competitive sentiment classification performance with substantially smaller saved model weights. The tuned LoRA model slightly outperformed the full fine-tuning baseline in test accuracy and F1-score while retaining the efficiency advantages of parameter-efficient fine-tuning.
