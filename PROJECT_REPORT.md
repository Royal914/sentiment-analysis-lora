# Final Experimental Results

## 1. Hyperparameter Tuning

Hyperparameter tuning was performed to improve the performance of the initial LoRA sentiment classification model. The following parameters were explored:

- Learning rate: `5e-5`, `1e-4`, `2e-4`
- LoRA rank: `4`, `8`, `16`, `32`
- LoRA dropout: `0.05`, `0.1`, `0.2`
- Training epochs: `1`, `2`, `3`

The best configuration based on validation F1-score was:

| Hyperparameter | Selected value |
|---|---:|
| Learning rate | 0.0002 |
| LoRA rank (r) | 32 |
| LoRA alpha | 64 |
| LoRA dropout | 0.1 |
| Training epochs | 3 |
| Batch size | 8 |
| Target modules | q_lin, v_lin |
| Best checkpoint | Epoch 2 |

Although training ran for three epochs, the checkpoint from epoch 2 was selected based on validation F1-score. The third epoch showed signs of overfitting, as training loss decreased while validation loss increased.

## 2. Final Test Results

The final tuned LoRA model was evaluated on the held-out IMDb test subset containing 5,000 reviews.

| Metric | Final tuned LoRA |
|---|---:|
| Accuracy | 88.42% |
| Precision | 87.42% |
| Recall | 89.82% |
| F1-score | 88.60% |
| Test loss | 0.2926 |

## 3. Model Comparison

The following table compares the original LoRA model, full fine-tuning model, and tuned LoRA model.

| Metric | Original LoRA | Full Fine-tuning | Tuned LoRA |
|---|---:|---:|---:|
| Accuracy | 87.24% | 88.18% | **88.42%** |
| Precision | 86.15% | 86.45% | **87.42%** |
| Recall | 88.83% | **90.62%** | 89.82% |
| F1-score | 87.47% | 88.49% | **88.60%** |
| Test loss | 0.3077 | 0.2990 | **0.2926** |

The tuned LoRA model achieved the highest accuracy and F1-score among the three experiments. Full fine-tuning achieved the highest recall.

## 4. Parameter Efficiency and Storage

The original LoRA configuration used approximately 1.09% trainable parameters.

The tuned LoRA configuration uses a higher rank and therefore more adapter parameters than the original configuration. Its saved adapter weights occupy approximately 4.51 MB.

For comparison, the previously saved full fine-tuned model weights occupied approximately 255.43 MB.

The tuned adapter is approximately 98.2% smaller than those full model weights. However, the adapter is not a standalone model: the original DistilBERT base model is still required for inference.

## 5. Conclusion

This project demonstrates parameter-efficient fine-tuning using Low-Rank Adaptation (LoRA) for binary sentiment classification on the IMDb movie review dataset.

The initial LoRA model achieved 87.24% test accuracy. Through systematic hyperparameter tuning, the final LoRA model achieved 88.42% accuracy and an F1-score of 88.60%.

The tuned LoRA model slightly outperformed the full fine-tuning baseline in accuracy and F1-score while retaining the storage advantages of adapter-based fine-tuning.

These results demonstrate that LoRA can provide a practical balance between predictive performance, trainable parameter efficiency, and model storage requirements.

## 6. Limitations and Future Work

- The experiments used sampled subsets of the IMDb dataset rather than the entire training and test datasets.
- Validation results may vary because the validation set contains 500 examples.
- Additional random seeds and repeated experiments would help assess result stability.
- Future work could explore larger datasets, additional transformer architectures, and inference latency comparisons.
- Confidence intervals or statistical significance tests could help determine whether small performance differences between models are meaningful.
