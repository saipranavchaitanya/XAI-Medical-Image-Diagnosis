# Explainable Deep Learning Framework for Transparent Medical Image Diagnosis

### Integrating Deep Learning, Visual Explainability, Statistical Feature Analysis and Rule-Based Interpretability

**An Explainable Artificial Intelligence (XAI) framework for medical
image classification.**

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange?logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red?logo=keras)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit)
![Domain](https://img.shields.io/badge/Domain-Medical%20AI-green)
![Research](https://img.shields.io/badge/Research-Explainable%20AI-purple)

------------------------------------------------------------------------

## 1. Project Overview

**Explainable Deep Learning Framework for Transparent Medical Image
Diagnosis** is an academic research project that combines deep learning
and Explainable Artificial Intelligence (XAI) to classify medical images
and provide multiple forms of explanations for model predictions.

Deep learning models can learn complex patterns from medical images, but
their decision-making processes are often difficult to interpret. This
project investigates an integrated framework that combines:

1.  **Visual explanations:** Grad-CAM and Statistical Feature Map
    Overlay Visualization (SFMOV).
2.  **Statistical explanations:** Deep feature extraction, statistical
    feature engineering and ZFMIS feature selection.
3.  **Rule-based explanations:** Decision Tree-based rule generation and
    model-fidelity analysis.

The classification backbone is **MobileNetV2 with transfer learning**.
The framework is experimentally investigated using five medical imaging
datasets and is integrated into a Streamlit research application.

> **Core workflow:** Medical image → preprocessing → deep learning
> prediction → visual/statistical/rule-based explanations → explanation
> evaluation.

## 2. Problem Statement

Although deep learning models can achieve strong performance in medical
image classification, a predicted class and confidence score do not
necessarily explain which image regions or learned characteristics
influenced the prediction.

This creates an interpretability gap between predictive performance and
human understanding. The project investigates a framework that combines
classification with visual, statistical and rule-based explanations, and
evaluates these explanations using quantitative measures.

## 3. Objectives

-   Develop medical image classification models using MobileNetV2
    transfer learning.
-   Apply image preprocessing and training augmentation where
    configured.
-   Extract deep feature representations from medical images.
-   Calculate statistical characteristics from deep features.
-   Apply Zero-based Filtering and Mutual Information Selection (ZFMIS).
-   Generate visual explanations using Grad-CAM.
-   Generate feature-map visualizations using SFMOV.
-   Train Decision Tree models for interpretable rule analysis.
-   Evaluate explanation quality using faithfulness and similarity
    metrics.
-   Integrate model predictions and available explanations into a
    Streamlit application.
-   Investigate the framework across five medical imaging datasets.

## 4. Datasets

The project contains five separate dataset-specific classification
tasks. These datasets are **not** combined into one common five-dataset
classifier.

  -----------------------------------------------------------------------
  Dataset                 Imaging modality        Classification task
  ----------------------- ----------------------- -----------------------
  COVID-19 Radiography    Chest X-ray             COVID, Lung Opacity,
  Database                                        Normal, Viral Pneumonia

  BTTypes                 Breast tissue images    Benign / Malignant

  Breast Ultrasound       Ultrasound              Dataset-configured
                                                  classes; binary
                                                  benign/malignant task

  Lung and Colon          Histopathology          Five-class
  Histopathological                               classification
  Images                                          

  ACRIMA                  Retinal fundus          Glaucoma / Normal
  -----------------------------------------------------------------------

Dataset-specific class mappings, preprocessing and model configurations
must be kept consistent with the corresponding training metadata.
Dataset sources and licenses should be acknowledged individually in the
final repository and research publication.

## 5. Proposed System Architecture

``` mermaid
flowchart TD
    A["Five Medical Imaging Datasets"] --> B["Image Preprocessing"]
    B --> C["Dataset-specific MobileNetV2"]
    C --> D["Medical Image Classification"]
    C --> E["Deep Feature Extraction"]
    D --> F["Predicted Class and Confidence"]
    E --> G["128-D Deep Feature Representation"]
    G --> H["26 Statistical Features"]
    H --> I["ZFMIS Feature Selection"]
    I --> J["Decision Tree / Rule Analysis"]
    C --> K["Grad-CAM"]
    C --> L["SFMOV"]
    K --> M["Visual Explanations"]
    L --> M
    J --> N["Rule-based Explanation"]
    F --> O["Explainable Prediction Report"]
    M --> O
    N --> O
    O --> P["Quantitative Evaluation"]
```

### Architecture stages

1.  **Image input:** Load a medical image from the selected dataset.
2.  **Preprocessing:** Convert to RGB, resize and apply the required
    MobileNetV2 preprocessing.
3.  **Deep learning:** Process the image using the dataset-specific
    trained MobileNetV2 model.
4.  **Classification:** Produce class probabilities, predicted class and
    confidence.
5.  **Deep feature extraction:** Obtain the configured 128-dimensional
    deep representation.
6.  **Statistical feature extraction:** Calculate 26 statistical
    features from the deep representation.
7.  **Feature selection:** Apply dataset-specific ZFMIS selection.
8.  **Rule analysis:** Use Decision Trees to investigate interpretable
    relationships and model fidelity.
9.  **Visual explanations:** Generate Grad-CAM and SFMOV visualizations.
10. **Evaluation and reporting:** Assess classification and explanation
    results and present the available information.

## 6. Methodology

### 6.1 Image preprocessing

The application converts uploaded images to RGB and resizes them to
**224 × 224 × 3** before applying the MobileNetV2 preprocessing
function. Dataset-specific preparation and augmentation are applied as
configured during training.

### 6.2 MobileNetV2 transfer learning

MobileNetV2 is a convolutional neural network designed for
computationally efficient image recognition. It uses inverted residual
blocks and linear bottlenecks.

``` mermaid
flowchart TD
    A["Input image: 224 × 224 × 3"] --> B["MobileNetV2 backbone"]
    B --> C["Convolutional feature maps"]
    C --> D["Global average pooling"]
    D --> E["Dataset-specific classification head"]
    E --> F["Class probabilities"]
    F --> G["Predicted class"]
```

The training workflow uses pretrained weights, a dataset-specific
classification head, training and validation, optional fine-tuning of
selected layers, and saving of the selected model. Exact training
settings should be documented from the corresponding experiment
configuration.

### 6.3 Deep feature extraction

The trained network is used to extract a **128-dimensional deep feature
representation**. These learned numerical features are used for
downstream statistical feature analysis.

### 6.4 Statistical feature extraction

The framework calculates 26 statistical characteristics from the deep
feature representation:

    No. Feature                             No. Feature
  ----- --------------------------------- ----- -----------------------------
      1 Mean                                 14 Shannon entropy
      2 Median                               15 Range
      3 Variance                             16 Skewness
      4 Geometric mean                       17 Maximum
      5 Standard deviation                   18 Signal-to-noise ratio (SNR)
      6 Minimum                              19 10th percentile
      7 Autocorrelation                      20 25th percentile
      8 Interquartile range (IQR)            21 50th percentile
      9 Kurtosis                             22 75th percentile
     10 Entropy                              23 Harmonic mean
     11 Energy                               24 Coefficient of variation
     12 Contrast                             25 Standard error of the mean
     13 Median absolute deviation (MAD)      26 Root mean square (RMS)

### 6.5 ZFMIS feature selection

ZFMIS is used to identify relevant statistical features through two main
operations:

-   **Zero-based filtering:** Filter features according to the
    configured zero-value and variation criteria.
-   **Mutual Information ranking:** Rank retained features according to
    their statistical relationship with the target variable.

``` mermaid
flowchart TD
    A["26 statistical features"] --> B["Zero-based filtering"]
    B --> C["Retained features"]
    C --> D["Mutual Information ranking"]
    D --> E["Feature ranking"]
    E --> F["Top-k feature selection"]
    F --> G["Selected feature subset"]
    G --> H["Decision Tree experiments"]
```

Candidate subset sizes investigated include 3, 6, 9, 12, 15 and 18. The
selected subset and retained feature count are dataset- and
experiment-specific; they should be read from the final experiment
artifacts rather than assumed to be identical across datasets.

### 6.6 Grad-CAM

Gradient-weighted Class Activation Mapping (Grad-CAM) uses gradients of
a target class with respect to convolutional feature maps to produce a
visual heatmap.

``` mermaid
flowchart TD
    A["Input medical image"] --> B["Trained MobileNetV2"]
    B --> C["Convolutional feature maps"]
    C --> D["Target class score"]
    D --> E["Calculate gradients"]
    E --> F["Calculate channel weights"]
    F --> G["Generate class activation map"]
    G --> H["ReLU and normalize"]
    H --> I["Resize heatmap"]
    I --> J["Overlay on original image"]
    J --> K["Grad-CAM explanation"]
```

The heatmap highlights regions that contribute to the model's selected
class score. It is an explanation of model behavior, not proof of
clinical reasoning.

### 6.7 SFMOV

Statistical Feature Map Overlay Visualization (SFMOV) generates a
heatmap-like representation from feature maps produced by the deep
learning network. The original implementation uses an equal-weight
combination of selected feature-map channels, followed by heatmap
generation and overlay on the input image.

The project also investigates comparisons between original and improved
SFMOV variants. These visualizations are evaluated experimentally rather
than assumed to be clinically meaningful.

### 6.8 Decision Tree-based rule analysis

Decision Trees provide human-readable conditions based on selected
statistical features. The project investigates both feature-based
classification and surrogate-model fidelity.

Illustrative rule (not an actual learned rule):

``` text
IF entropy <= threshold
AND energy > threshold
THEN predicted class = Class A
```

-   **Feature-based classification:** Evaluates whether selected
    statistical features predict the target labels.
-   **Rule fidelity:** Evaluates how closely a Decision Tree reproduces
    the predictions of the original MobileNetV2 model.

These are distinct objectives and their results must be reported
separately.

### 6.9 Explainability evaluation

  -----------------------------------------------------------------------
  Metric                              Purpose
  ----------------------------------- -----------------------------------
  Deletion AOPC                       Measures prediction changes as
                                      important regions are removed

  Insertion AOPC                      Measures prediction changes as
                                      important regions are restored

  Random deletion/insertion           Provides perturbation baselines

  Pearson correlation                 Measures linear similarity between
                                      explanation maps

  SSIM                                Measures structural similarity

  Top-20% IoU                         Measures overlap between selected
                                      important regions

  Rule fidelity                       Measures agreement between
                                      surrogate and original model
                                      predictions
  -----------------------------------------------------------------------

Classification metrics include accuracy, precision, recall, F1-score,
specificity and ROC-AUC.

``` mermaid
flowchart TD
    A["Original image"] --> B["Generate explanation map"]
    B --> C["Rank image regions"]
    C --> D["Deletion experiment"]
    C --> E["Insertion experiment"]
    D --> F["Remove important regions"]
    E --> G["Restore important regions"]
    F --> H["Measure target-class score"]
    G --> H
    H --> I["Calculate AOPC"]
    I --> J["Compare with random baseline"]
```

## 7. Experimental Workflow

``` mermaid
flowchart TD
    A["Dataset collection"] --> B["Dataset inspection and audit"]
    B --> C["Preprocessing"]
    C --> D["Train / validation / test split"]
    D --> E["MobileNetV2 training"]
    E --> F["Classification evaluation"]
    E --> G["Deep feature extraction"]
    G --> H["Statistical feature extraction"]
    H --> I["ZFMIS feature selection"]
    I --> J["Decision Tree and rule analysis"]
    E --> K["Grad-CAM generation"]
    E --> L["SFMOV generation"]
    J --> M["Explainability evaluation"]
    K --> M
    L --> M
    F --> N["Experimental analysis"]
    M --> N
    N --> O["Streamlit application and reporting"]
```

Example dataset split counts recorded in the available experiment
artifacts:

**ACRIMA**

  Split          Images
  ------------ --------
  Training        4,200
  Validation        900
  Testing           900
  Total           6,000

**BTTypes**

  Split          Images
  ------------ --------
  Training        1,680
  Validation        360
  Testing           360
  Total           2,400

Split counts and ratios are dataset-specific. Duplicate-image and
data-leakage audits must be completed and documented before final
publication.

## 8. Selected Experimental Results

The following are selected results recorded in the available experiment
artifacts. They should be checked against the canonical result files
before being treated as final publication results.

### BTTypes classification

  Metric                 Result
  -------------------- --------
  Test accuracy          99.44%
  Weighted precision     99.44%
  Weighted recall        99.44%
  Weighted F1-score      99.44%

### COVID-19 classification

  Metric                Result
  ------------------- --------
  Test accuracy         93.73%
  Weighted F1-score     93.73%
  Test samples           3,175

### ACRIMA classification

  Metric               Result
  ------------------ --------
  Test samples            900
  Test accuracy        98.78%
  Grad-CAM samples        900

The experimental work also includes Grad-CAM deletion/insertion tests,
random perturbation baselines, original-versus-improved SFMOV
comparisons, Pearson correlation, SSIM, Top-20% IoU and Decision Tree
rule-fidelity analysis.

**Reporting note:** Results must always be associated with their
dataset, split, sample count, model version and evaluation protocol.
Unresolved data-overlap or protocol-verification issues must be
disclosed and resolved before publication.

## 9. Streamlit Application

The Streamlit application provides an interface for selecting a dataset,
uploading an image and viewing the available prediction and explanation
outputs.

### Application features

1.  Select one of the five configured datasets.
2.  Upload a PNG or JPG medical image.
3.  Preprocess the uploaded image.
4.  Load the corresponding dataset-specific MobileNetV2 model.
5.  Display predicted class and confidence.
6.  Display class probabilities.
7.  Generate Grad-CAM visualization.
8.  Generate original SFMOV visualization.
9.  Display the 128-dimensional deep representation.
10. Display the 26 statistical features.
11. Display dataset-specific ZFMIS feature information.
12. Display available dataset-level rule-fidelity information.
13. Present a final prediction and explanation report.

``` mermaid
flowchart TD
    A["Launch Streamlit"] --> B["Select dataset"]
    B --> C["Upload medical image"]
    C --> D["Preprocess image"]
    D --> E["Load corresponding model"]
    E --> F["Generate prediction"]
    F --> G["Display class and confidence"]
    F --> H["Generate Grad-CAM"]
    F --> I["Generate SFMOV"]
    F --> J["Extract deep features"]
    J --> K["Calculate statistical features"]
    K --> L["Apply dataset-specific ZFMIS configuration"]
    L --> M["Display available rule-fidelity information"]
    G --> N["Final explainable report"]
    H --> N
    I --> N
    K --> N
    M --> N
```

**Implementation note:** Displaying saved dataset-level rule-fidelity
information does not necessarily mean the application performs verified
live surrogate inference for every uploaded image and dataset. The
distinction should be maintained in the interface and research
reporting.

## 10. Technologies and Tools

  Technology           Purpose
  -------------------- ---------------------------------------------
  Python               Main programming language
  TensorFlow / Keras   Deep learning
  MobileNetV2          Image classification and feature extraction
  NumPy                Numerical computation
  Pandas               Data processing
  Scikit-learn         Decision Trees and evaluation
  SciPy                Statistical calculations
  scikit-image         Image similarity evaluation
  OpenCV               Image processing
  Pillow               Image loading and conversion
  Matplotlib           Visualization
  Streamlit            Interactive application
  Google Colab         Model development and experiments
  VS Code              Application development
  Git / GitHub         Version control

## 11. Repository Structure

The following is a suggested logical structure. Update it to match the
actual files and folders committed to the repository.

``` text
XAI_Medical_Image_Project/
│
├── README.md
├── requirements.txt
├── app.py
│
├── src/
│   ├── __init__.py
│   ├── prediction.py
│   ├── statistical_features.py
│   ├── sfmov.py
│   └── gradcam.py
│
├── models/
│   ├── covid_baseline_mobilenetv2.keras
│   ├── bttypes_mobilenetv2_best.keras
│   ├── breast_ultrasound_mobilenetv2_best.keras
│   ├── lung_colon_mobilenetv2_best.keras
│   └── acrima_mobilenetv2_best.keras
│
├── artifacts/
│   ├── covid/
│   ├── bttypes/
│   ├── breast_ultrasound/
│   ├── lung_colon/
│   └── acrima/
│
├── notebooks/
│   ├── 01_COVID19_Model.ipynb
│   ├── 02_BTTypes_Model.ipynb
│   ├── 03_Breast_Ultrasound_Model.ipynb
│   ├── 04_Lung_Colon_Model.ipynb
│   └── 05_ACRIMA_Model.ipynb
│
├── reports/
│   ├── experimental_results/
│   ├── evaluation_reports/
│   └── research_documentation/
│
└── .gitignore
```

Large datasets, model weights and generated artifacts may need external
storage or Git LFS. Do not commit private or restricted datasets.

## 12. Installation and Execution

### Prerequisites

-   Python version compatible with the pinned project dependencies.
-   pip
-   Git
-   VS Code or another Python IDE
-   Google Colab with GPU access for training, if required

### Step 1: Clone the repository

``` bash
git clone https://github.com/saipranavchaitanya/XAI_Medical_Image_Project.git
```

Replace the URL with the actual repository URL if the repository has a
different name.

### Step 2: Navigate to the project

``` bash
cd XAI_Medical_Image_Project
```

### Step 3: Create a virtual environment

``` bash
python -m venv .venv
```

Activate on Windows:

``` bash
.venv\Scripts\activate
```

### Step 4: Install dependencies

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5: Run the application

``` bash
streamlit run app.py
```

The application will provide a local URL in the terminal. The trained
model files and configuration files must exist at the paths expected by
the application. The dependency file should reflect the versions tested
in the actual development environment.

## 13. Research Significance

This project investigates the integration of multiple explainability
approaches in medical image classification:

-   Deep learning-based classification using MobileNetV2.
-   Statistical analysis of learned deep representations.
-   Zero-based filtering and Mutual Information feature selection.
-   Visual explanation using Grad-CAM.
-   Feature-map visualization using SFMOV.
-   Interpretable Decision Tree rule analysis.
-   Quantitative evaluation of explanation faithfulness and similarity.
-   Experimental investigation across different imaging modalities.

The purpose is to study how complementary explanation techniques can
make model behavior easier to inspect and evaluate. The explanations are
research outputs and are not substitutes for clinical validation.

## 14. Reference and Related Work

The project investigates methods from the literature on explainable AI
and medical image classification, including:

-   MobileNetV2: Inverted Residuals and Linear Bottlenecks.
-   Grad-CAM: Visual Explanations from Deep Networks via Gradient-based
    Localization.
-   Mutual Information-based feature selection.
-   Decision Tree surrogate models and model fidelity.
-   Structural Similarity Index (SSIM) and perturbation-based
    explanation evaluation.

Add complete bibliographic details, DOI links and dataset citations for
the exact papers and resources used in the final research manuscript.
Verify the title, journal and publication details of any
project-specific reference before citing it.

## 15. Limitations and Research Considerations

-   High classification accuracy does not establish clinical
    reliability.
-   Heatmaps are not proof that a model uses disease-specific evidence.
-   Dataset-specific class mappings and preprocessing must match
    training metadata.
-   A surrogate Decision Tree may not fully reproduce the original
    model.
-   Classification accuracy and rule fidelity measure different
    objectives.
-   Duplicate images and cross-split leakage must be audited.
-   Explanation metrics depend on the perturbation protocol and
    implementation.
-   Independent external validation is required before considering
    clinical applicability.
-   Dataset-specific artifacts and application integrations must be
    verified before release.

> **Clinical disclaimer:** This project is an academic research
> prototype for educational and research purposes. It is not clinically
> validated and must not be used for medical diagnosis, treatment
> selection or clinical decision-making.

## 16. Future Enhancements

-   Improve the robustness and consistency of visual explanations.
-   Investigate adaptive SFMOV weighting strategies.
-   Improve statistical feature selection.
-   Investigate more interpretable surrogate models.
-   Complete rigorous duplicate and data-leakage audits.
-   Improve model calibration and uncertainty estimation.
-   Evaluate explanations using additional quantitative metrics.
-   Integrate additional medical imaging datasets.
-   Improve the Streamlit interface and reporting.
-   Perform external validation using independent datasets.
-   Conduct expert evaluation before any clinical applicability claims.

## 17. Project Information

  ---------------------------------------------------------------------------------------
  Field                               Details
  ----------------------------------- ---------------------------------------------------
  Project title                       Explainable Deep Learning Framework for Transparent
                                      Medical Image Diagnosis

  Domain                              Artificial Intelligence and Machine Learning

  Subdomain                           Deep Learning and Explainable AI

  Language                            Python

  Classification model                MobileNetV2

  Visual explanation                  Grad-CAM and SFMOV

  Statistical analysis                Deep features, 26 statistical features and ZFMIS

  Rule analysis                       Decision Tree-based analysis

  Application                         Streamlit

  Development platforms               Google Colab and Visual Studio Code

  GitHub profile                      [Sai Pranav
                                      Chaitanya](https://github.com/saipranavchaitanya)
  ---------------------------------------------------------------------------------------

## 18. Conclusion

This project investigates an integrated explainable deep learning
framework for medical image classification. It combines
MobileNetV2-based classification with statistical feature engineering,
ZFMIS feature selection, Grad-CAM, SFMOV and Decision Tree-based rule
analysis.

It also investigates quantitative evaluation of explanation quality
through faithfulness, similarity and rule-fidelity experiments.

The overall research goal is to contribute to more interpretable and
transparent medical image classification systems.

**Making medical AI predictions more understandable, measurable and
transparent.**

------------------------------------------------------------------------

**Explainable AI \| Deep Learning \| Medical Image Analysis**

*Research prototype --- for academic and educational purposes.*
