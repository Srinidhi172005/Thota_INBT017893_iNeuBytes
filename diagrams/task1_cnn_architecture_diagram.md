# Task 1 CNN Architecture Diagram

```mermaid
flowchart LR
  A[CIFAR-10 Images 32x32x3] --> B[Normalize Pixels]
  B --> C[Traditional CNN]
  C --> C1[Conv + ReLU]
  C1 --> C2[Max Pooling]
  C2 --> C3[Dense + Softmax]
  B --> D[Customized CNN]
  D --> D1[Data Augmentation]
  D1 --> D2[Conv Blocks + BatchNorm]
  D2 --> D3[Dropout Regularization]
  D3 --> D4[Global Average Pooling]
  D4 --> D5[Dense + Softmax]
  C3 --> E[Metrics and Confusion Matrix]
  D5 --> E
```
