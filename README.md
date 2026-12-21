# AI-Based Disaster Information Analysis for Emergency Response

## 1. Project Overview

This research explores the use of Artificial Intelligence (AI) and Machine Learning (ML) to classify disaster-related information collected from social media.

The goal is to investigate how textual and visual information can be analyzed and categorized to support the organization of disaster-related information for emergency response.

**Dataset:** CrisisMMD  
**Main task:** Humanitarian information classification  
**Models:** Logistic Regression, MobileNetV2, and Multimodal Feature Fusion

## 2. Dataset Source

This project uses the publicly available **CrisisMMD dataset**, developed by researchers at Qatar Computing Research Institute (QCRI).

- [CrisisMMD on Hugging Face](https://huggingface.co/datasets/QCRI/CrisisMMD)
- [CrisisMMD research paper](https://ojs.aaai.org/index.php/ICWSM/article/view/15037)

The dataset contains disaster-related social media posts and associated images from natural disasters.

The annotation files were downloaded in JSON format. Corresponding images were obtained from the dataset repository using Git LFS.

## 3. Dataset Preprocessing

The original dataset was divided into training, validation, and testing sets.

| Dataset split | Original records | Clean records |
|---|---:|---:|
| Training | 13,608 | 11,111 |
| Validation | 2,237 | 2,237 |
| Testing | 2,237 | 2,237 |

The preprocessing steps included:

- Loading JSON annotation files using Pandas.
- Checking missing values and duplicate tweet IDs.
- Removing duplicate and missing records.
- Removing training records with conflicting labels.
- Converting humanitarian categories into numerical labels.
- Loading and preprocessing associated images.
- Resizing images to 224 × 224 pixels.

A total of 15,585 unique image paths were successfully downloaded and checked.

## 4. Classification Categories

The research uses eight humanitarian information categories:

1. Affected individuals
2. Infrastructure and utility damage
3. Injured or dead people
4. Missing or found people
5. Not humanitarian
6. Other relevant information
7. Rescue, volunteering, or donation effort
8. Vehicle damage

## 5. Methodology

Three classification approaches were investigated.

### A. Text-Based Classification

- TF-IDF feature extraction.
- Unigram and bigram features.
- Multinomial Naive Bayes baseline.
- Logistic Regression classifier.
- Hyperparameter experiments using different C values and class-weight settings.

### B. Image-Based Classification

- MobileNetV2 pretrained on ImageNet.
- Transfer learning using a frozen feature extraction base.
- Global Average Pooling.
- Dropout and a Dense classification layer.
- Eight-class softmax output.

### C. Multimodal Classification

- TF-IDF features extracted from social media text.
- Visual features extracted using MobileNetV2.
- Text and image features combined using feature fusion.
- Logistic Regression used for final classification.

## 6. Experimental Results

The following table presents the final test-set performance.

| Evaluation metric | Text-based | Image-based | Multimodal |
|---|---:|---:|---:|
| Accuracy | 47.97% | 51.99% | 46.36% |
| Macro F1 | 35.18% | 33.30% | 31.25% |
| Weighted F1 | 49.29% | 50.04% | 47.59% |
| Macro Precision | Not recorded | 38.74% | 30.33% |
| Macro Recall | Not recorded | 31.73% | 33.29% |

### Main Findings

- The text-based model achieved the highest Macro F1 score.
- The image-based model achieved the highest accuracy and Weighted F1 score.
- The multimodal model did not improve overall classification performance compared with the individual approaches.
- Class imbalance affected the classification of minority categories.

## 7. Limitations

- The dataset contains a highly imbalanced distribution of humanitarian categories.
- Some categories have very few training examples.
- Classification performance varies considerably across categories.
- Multimodal feature fusion did not produce an overall performance improvement.
- The system is an experimental classification approach and has not been validated for real-world emergency-response decisions.

## 8. Repository Structure

```text
AI-Based-Disaster-Information-Analysis/
│
├── README.md
└── Disaster_AI_Research.ipynb
```

## 9. Technologies Used

- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn
- TensorFlow / Keras
- MobileNetV2
- Matplotlib
- Hugging Face Datasets
- Git LFS

## 10. How to Run

1. Open `Disaster_AI_Research.ipynb` in Google Colab.
2. Download the CrisisMMD annotation files and associated images from the original dataset source.
3. Configure the dataset paths according to the notebook.
4. Execute the notebook cells in order.
5. Review the preprocessing, training, and evaluation results.

## 11. Research Reference

F. Alam, F. Ofli, and M. Imran, "CrisisMMD: Multimodal Twitter Datasets from Natural Disasters," Proceedings of the International AAAI Conference on Web and Social Media (ICWSM), 2018.

---

**Research Project:** AI-Based Disaster Information Analysis for Emergency Response  
**Author:** Nadim Jahan  
**Institution:** American International University-Bangladesh (AIUB)
