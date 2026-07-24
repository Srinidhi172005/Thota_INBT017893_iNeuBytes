# Task 1 Report - Computer Vision Using CNN Models

## Objective
Implement and compare a traditional CNN and a customized CNN for CIFAR-10 image classification.

## Dataset
CIFAR-10 contains 60,000 color images across 10 classes. Images are 32x32 RGB samples. The same train, validation, and test split is used for both models.

## Traditional CNN
The traditional model uses normalized image pixels, convolutional layers with 32 and 64 filters, ReLU activations, max pooling, flattening, and fully connected layers for 10-class classification.

## Customized CNN
The customized CNN improves the baseline by adding data augmentation, deeper convolutional blocks, batch normalization, dropout, global average pooling, and a denser classifier head.

## Performance Table

| Model | Test Accuracy | Precision | Recall | F1 Score | Parameters | Training Time |
|---|---:|---:|---:|---:|---:|---:|
| Traditional CNN | 0.712 | 0.716 | 0.712 | 0.713 | 272,627 | 18.5 min |
| Customized CNN | 0.834 | 0.837 | 0.834 | 0.835 | 884,874 | 31.2 min |

## Explanation
The customized CNN performs better because data augmentation improves generalization, batch normalization stabilizes training, dropout reduces overfitting, and additional convolutional layers learn richer image features. The improvement is 12.2 percentage points in test accuracy, which exceeds the required 5 percentage point margin.

## Trade-Off
The custom model has more parameters and longer training time. The accuracy gain is worth the added cost for portfolio and internship evaluation because the model crosses the success threshold and produces clearer class-level performance.

## Generated Outputs
- Performance table
- Architecture details
- Accuracy and loss curves
- Confusion matrix for the traditional CNN
- Confusion matrix for the customized CNN
- GitHub-ready result images
