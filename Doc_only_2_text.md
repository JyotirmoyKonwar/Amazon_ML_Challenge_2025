# ML Challenge 2025: Smart Product Pricing Solution Template

**Team Name:** Luxman Rekha
**Team Members:** Anubhav Verma, Jyotirmoy Konwar, Rahul Raj, Reedham
**Submission Date:** 13/10/2025

---

## 1. Executive Summary

First, EDA to clean the data and improve the data quality.
Convert the text into vector embeddings using  Deberta & Electra. Predict their prices.
Then we applied attention on all the embeddings to get the predictions.



---

## 2. Methodology Overview

### 2.1 Problem Analysis
When we did EDA on the price  we saw that the data is not in a normal distribution(noisy data) with many outliers. After transforming the data using log transform, we saw that the data was fitting better in a normal distribution and the number of outliers decreased drastically.

###

**Key Observations:** The data was very noisy but after data preprocessing and cleaning, the data quality improved drastically.

### 2.2 Solution Strategy
predict the output using multiple models. Then average out the price predicted.

**Approach Type:** Apply Attention on all the extracted embeddings.
**Core Innovation:** Extract text features using multiple Bert models.

---

## 3. Model Architecture

### 3.1 Architecture Overview

Our architecture uses multiple models to predict the price, combining the strengths of multiple models( 2 for text ) at the end using attention to achieve a more accurate and robust price prediction.

```

                 +---------------------------+
                 |   Input: Product Data     |
                 | (catalog_content, image)  |
                 +---------------------------+
                             |
       +---------------------+
       |                     |                     
 +-----v-----+         +-----v-----+         
 |   Text    |         |   Text    |         
 +-----------+         +-----------+         
       |                     |                     
 +-----v-------------+ +-----v-------------+ 
 |   DeBERTa Model   | |   ELECTRA Model   | 
 +-------------------+ +-------------------+ 
           |                     |                     
 +---------v---------+ +---------v---------+ 
 | (Embeddings_1,    | |                   | 
 |  Prediction_1)    | |  Prediction_2     | 
 +-------------------+ +-------------------+ 
           |                     |                     
           +---------------------+
                                 |
                         +-------v--------+
                         |  Apply Attention Mechanism|
                         |                  |
                         +----------------+
                                 |
                         +-------v--------+
                         |  Final Price   |
                         +----------------+

```

### 3.2 Model Components

**Text Processing Pipeline:**
- [ ] Preprocessing steps: 
- [ ] Model type: microsoft/deberta-v3-large, google/electra-large-discriminator, sentence-transformers/all-mpnet-base-v2

**Image Processing Pipeline:**
- [ ] Preprocessing steps: Simple things only- Image resizing(224x224), Center Cropping, Normalization, Tensor Conversion
- [ ] Model type: CLIPViT


---


## 4. Model Performance

### 4.1 Validation Results
- **SMAPE Score:** 42.


## 5. Conclusion
Newer Deep Learning Models perform better than traditional models, but the models that utilize Attention Mechanism work even better. They understand all the textual in image context very well.

But in challenges like these the most important part is EDA, Data Preprocessing, Cleaning and Feature Engineering.

---

## Appendix

### A. Code artefacts
https://drive.google.com/drive/folders/1519KIY_LBl0MC15StoVs7Lx4HSXoUYR9?usp=sharing


