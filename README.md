# HAM10000-Multimodal-Ensemble
A progressive multimodal deep learning framework for skin lesion classification on the HAM10000 dataset. Implements 9 models (DenseNet121, ConvNeXt, EfficientNet, and InceptionResNetV2), clinical metadata fusion, fine-tuning, and a final ensemble model achieving 81.68% accuracy.


# HAM10000 Multimodal Ensemble for Skin Lesion Classification

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📌 Overview
This repository contains the official implementation of a progressive multimodal deep learning framework for skin lesion classification on the **HAM10000** dataset. The study evaluates **nine model configurations** arranged in five progressive groups, ranging from image-only baselines to multimodal fusion and a final ensemble model. 

The primary goal is to address the severe class imbalance and visual similarity challenges in dermoscopic images by integrating **clinical metadata** (patient age, sex, and lesion localization) and applying **model ensembling**.

## 📂 Repository Contents
The code is organized into nine standalone notebooks, each corresponding to one or more models from the paper. The filename indicates the model architecture and its final validation accuracy.

| File Name | Model(s) Covered | Description |
| :--- | :--- | :--- |
| `DenseNet121_fine_tuning_54_07.ipynb` | **Model 1 & 2** | DenseNet121 baseline (frozen) and fine-tuned version. |
| `ConvNeXt_Small_agmatation_55_37.ipynb` | **Model 3** | ConvNeXt-Small image-only baseline. |
| `InceptionResNetV2_61_01_.ipynb` | **Model 4** | InceptionResNetV2 image-only baseline. |
| `EfficientNetB0(69_90).ipynb` | **Model 5** | EfficientNetB0 image-only baseline (best image-only model). |
| `EfficientNetB1_augmentation_faradata_71_89_.ipynb` | **Model 6** | EfficientNetB1 with fine-tuning and data augmentation. |
| `EfficientNetB1_metadata_74_64_.ipynb` | **Model 7** | Multimodal EfficientNetB1 fused with clinical metadata. |
| `ConvNeXt_Tiny_Faradade_Finetuning_79_83.ipynb` | **Model 8** | Multimodal ConvNeXt-Tiny with metadata and fine-tuning (best single model). |
| `efficientnetb1_convnext_tiny_81_68_.ipynb` | **Model 9** | Final ensemble model averaging Models 7 and 8 (highest accuracy). |

## 📊 Key Results
The table below summarizes the performance of the most clinically relevant models on the validation set.

| Model Architecture | Accuracy (%) | Weighted F1 | Macro F1 | Params (M) |
| :--- | :---: | :---: | :---: | :---: |
| EfficientNetB0 (Image-Only) | 69.90 | 0.72 | 0.52 | ~4.1 |
| EfficientNetB1 + Metadata (Model 7) | 74.64 | 0.76 | 0.59 | ~6.7 |
| ConvNeXt-Tiny + Metadata + FT (Model 8) | 79.83 | 0.79 | 0.60 | ~27.9 |
| **Ensemble (Model 9)** | **81.68** | **0.81** | **0.64** | **~34.6** |

> **Note:** The ensemble model reduced melanoma misclassification as nevi from 91 to 68 cases and increased correct dermatofibroma predictions from 9 to 13 compared to the best single model (Model 8).

## 🚀 How to Run the Code
All notebooks are designed to run directly in **Google Colab**. Follow these simple steps:

1. **Download the Dataset:**
   Download the HAM10000 dataset from [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000).

2. **Upload to Google Drive:**
   Upload the dataset (e.g., as `archive2.zip`) to your Google Drive.

3. **Open the Notebook in Colab:**
   Click on any `.ipynb` file in this repository, then click the **"Open in Colab"** badge (or go to [Google Colab](https://colab.research.google.com/), select "File" -> "Open notebook" -> "GitHub", and paste the repository URL).

4. **Run the Cells:**
   The first cell of each notebook will mount your Google Drive and unzip the dataset. Then, simply run all cells sequentially to train and evaluate the model.

> **Note:** The ensemble notebook (`efficientnetb1_convnext_tiny_81_68_.ipynb`) requires the trained weights from Model 7 and Model 8. Ensure you have run those notebooks first (or have the saved `.keras` files in your Google Drive).

📧 Contact
Elahe Ghiyabi
Department of Biomedical Engineering, University of Tabriz, Iran
Email: elaheghiyabi1996@gmail.com

📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
