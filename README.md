# HAM10000-Multimodal-Ensemble
A progressive multimodal deep learning framework for skin lesion classification on the HAM10000 dataset. Implements 9 models (DenseNet121, ConvNeXt, EfficientNet, and InceptionResNetV2), clinical metadata fusion, fine-tuning, and a final ensemble model achieving 81.68% accuracy.
# HAM10000 Multimodal Ensemble for Skin Lesion Classification

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📌 Overview
This repository contains the official implementation of a progressive multimodal deep learning framework for skin lesion classification on the **HAM10000** dataset. The study evaluates **nine model configurations** arranged in five progressive groups, ranging from image-only baselines to multimodal fusion and a final ensemble model. 

The primary goal is to address the severe class imbalance and visual similarity challenges in dermoscopic images by integrating **clinical metadata** (patient age, sex, and lesion localization) and applying **model ensembling**.

## 📂 Repository Structure
The code for all nine models is organized into five groups, corresponding to the progressive methodology of the paper:

```text
├── data_preprocessing/          # Scripts for image and metadata preprocessing
├── models/
│   ├── group1_image_only/       # Model 1 & 2: DenseNet121 (Frozen & Fine-Tuned)
│   ├── group2_architecture_exploration/ # Model 3, 4, 5: ConvNeXt, InceptionResNetV2, EfficientNetB0
│   ├── group3_finetuning/       # Model 6: EfficientNetB1 with Fine-Tuning
│   ├── group4_multimodal/       # Model 7 & 8: Metadata Fusion (EfficientNetB1 & ConvNeXt-Tiny)
│   └── group5_ensemble/         # Model 9: Final Ensemble (Averaging of Models 7 & 8)
└── results/                     # Confusion matrices and evaluation outputs
✨ Key Features
Image-Only Baselines: DenseNet121, ConvNeXt-Small, InceptionResNetV2, EfficientNetB0, EfficientNetB1.

Multimodal Fusion: Dual-branch architectures combining CNN backbones with a Multi-Layer Perceptron (MLP) for clinical metadata.

Fine-Tuning Strategy: Selective unfreezing of the top 30 layers with a low learning rate (1×10⁻⁶).

Ensemble Learning: Simple probability averaging of the two best multimodal models.

Class Imbalance Handling: Class-weighted loss functions and aggressive on-the-fly data augmentation.

📊 Key Results
The table below summarizes the performance of the most clinically relevant models on the validation set.

Model Architecture	Accuracy (%)	Weighted F1	Macro F1	Params (M)
EfficientNetB0 (Image-Only)	69.90	0.72	0.52	~4.1
EfficientNetB1 + Metadata (Model 7)	74.64	0.76	0.59	~6.7
ConvNeXt-Tiny + Metadata + FT (Model 8)	79.83	0.79	0.60	~27.9
Ensemble (Model 9)	81.68	0.81	0.64	~34.6
Note: The ensemble model reduced melanoma misclassification as nevi from 91 to 68 cases and increased correct dermatofibroma predictions from 9 to 13 compared to the best single model (Model 8).

🛠️ Installation & Requirements
To run the code in this repository, please install the required dependencies:

bash
pip install -r requirements.txt
requirements.txt includes:

tensorflow>=2.10.0

pandas

numpy

scikit-learn

matplotlib

seaborn

🚀 Usage
The code is modularized by group. To reproduce the experiments, run the scripts in the following order:

Data Preprocessing:

bash
python data_preprocessing/preprocess.py
Loads metadata, handles missing values, applies one-hot encoding, and builds the tf.data pipeline.

Group 1: Image-Only Baselines (Models 1 & 2)

bash
python models/group1_image_only/model1_densenet121_frozen.py
python models/group1_image_only/model2_densenet121_finetuned.py
Group 2: Architecture Exploration (Models 3, 4, 5)

bash
python models/group2_architecture_exploration/model3_convnext_small.py
python models/group2_architecture_exploration/model4_inceptionresnetv2.py
python models/group2_architecture_exploration/model5_efficientnetb0.py
Group 3: Fine-Tuning (Model 6)

bash
python models/group3_finetuning/model6_efficientnetb1_finetuned.py
Group 4: Multimodal Models (Models 7 & 8)

bash
python models/group4_multimodal/model7_efficientnetb1_metadata.py
python models/group4_multimodal/model8_convnext_tiny_metadata.py
Group 5: Ensemble Model (Model 9)

bash
python models/group5_ensemble/model9_ensemble.py
📁 Dataset
The experiments are conducted using the HAM10000 dataset. You can download the dataset from Kaggle:
🔗 Skin Cancer MNIST: HAM10000

Please ensure the dataset is placed in a directory named ham10000_data/ before running the scripts.

📝 Citation
If you use this code or find our work helpful, please cite our paper:

bibtex
@article{ghiyabi2026multimodal,
  title={A Progressive Multimodal Deep Learning Framework for Skin Lesion Classification: Integrating Clinical Metadata and Model Ensembling on the HAM10000 Dataset},
  author={Ghiyabi, Elahe},
  journal={[Journal Name]},
  year={2026}
}
📧 Contact
Elahe Ghiyabi
Department of Biomedical Engineering, University of Tabriz, Iran
Email: elaheghiyabi1996@gmail.com

📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
