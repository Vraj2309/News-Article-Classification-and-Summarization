# News Article Classification and Summarization using NLP

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E) ![Gradio](https://img.shields.io/badge/Gradio-Web%20App-orange) ![Accuracy](https://img.shields.io/badge/Best%20Accuracy-98.37%25-brightgreen)

## Overview

An end-to-end Natural Language Processing (NLP) system that automatically classifies news articles and generates concise summaries. The project compares classical machine learning approaches with transformer-based models and integrates them into an interactive Gradio application.

## Key Features

- Five news categories: Business, Entertainment, Politics, Sport and Tech.
- Classification using TF-IDF + Logistic Regression and fine-tuned DistilBERT.
- Extractive summarization using TextRank.
- Abstractive summarization using DistilBART.
- Support for pasted text, TXT files and PDF documents.
- Predicted category, confidence score, summary and article preview.
- Performance evaluation using classification metrics and ROUGE scores.

## System Architecture

```mermaid
flowchart TD
    A[News article: Text / TXT / PDF] --> B[Text extraction]
    B --> C[Fine-tuned DistilBERT]
    B --> D[Summarization]
    D --> E[TextRank]
    D --> F[DistilBART]
    C --> G[Gradio results]
    E --> G
    F --> G
```

The application uses DistilBERT for classification and lets users select either summarization method. TF-IDF + Logistic Regression serves as the classification benchmark.

## Tech Stack

| Component | Technologies |
|---|---|
| Programming | Python |
| Machine learning | Scikit-learn, TF-IDF, Logistic Regression |
| Deep learning | PyTorch, Hugging Face Transformers |
| NLP models | DistilBERT, DistilBART, TextRank |
| Text processing | NLTK, NetworkX, PyPDF |
| Evaluation | Accuracy, Precision, Recall, F1, ROUGE |
| User interface | Gradio |
| Development | Google Colab, Jupyter Notebook |

## Datasets

| Dataset | Purpose | Articles used |
|---|---|---:|
| [BBC News](https://huggingface.co/datasets/SetFit/bbc-news) | Classification | 1,225 |
| [CNN/DailyMail 3.0.0](https://huggingface.co/datasets/abisee/cnn_dailymail) | Summarization evaluation | 100 |

The BBC News dataset was divided into 980 training articles and 245 evaluation articles using a stratified 80:20 split with random seed 42.

## Methodology

### News Classification

- **TF-IDF + Logistic Regression:** Represents articles using up to 10,000 TF-IDF features and trains a linear classifier.
- **DistilBERT:** Fine-tunes `distilbert-base-uncased` for five-class classification over two epochs, retaining the checkpoint with the lowest evaluation loss.

### Text Summarization

- **TextRank:** Builds a sentence similarity graph and applies PageRank to select the three most important sentences in their original order.
- **DistilBART:** Uses `sshleifer/distilbart-cnn-12-6` to generate abstractive summaries with beam search.

## Experimental Results

### Classification Performance

| Model | Accuracy | Macro F1 | Correct predictions |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | **98.37%** | **0.983** | 241/245 |
| DistilBERT | 97.96% | 0.979 | 240/245 |

Both models performed comparably on BBC News. The classical baseline achieved slightly higher accuracy, with a difference of only one correctly classified article.

### Summarization Performance

Average ROUGE F1 scores on 100 CNN/DailyMail test articles:

| Metric | TextRank | DistilBART |
|---|---:|---:|
| ROUGE-1 | 0.280 | **0.358** |
| ROUGE-2 | 0.104 | **0.160** |
| ROUGE-L | 0.191 | **0.268** |

DistilBART achieved higher scores across all three metrics, including approximately 54% relative improvement in ROUGE-2 based on the rounded scores.

## Gradio Application

The application provides a simple interface for analyzing news articles:

1. Paste an article or upload a TXT/PDF file.
2. Select TextRank or DistilBART.
3. Click **Analyze Article**.
4. View the predicted category, confidence percentage, summary and article preview.

## Repository Structure

```text
News-Article-Classification-and-Summarization/
├── NEWS_NLP_PROJECT.ipynb
└── README.md
```

The notebook contains the project implementation, training, evaluation and application code.

## Getting Started

1. Clone the repository:

   ```bash
   git clone https://github.com/Vraj2309/News-Article-Classification-and-Summarization.git
   ```

2. Open `NEWS_NLP_PROJECT.ipynb` in [Google Colab](https://colab.research.google.com/).
3. Select **Runtime > Change runtime type > T4 GPU** (recommended).
4. Install dependencies using the notebook's setup cells. The main dependencies are:

   ```bash
   pip install transformers datasets torch scikit-learn nltk networkx rouge-score pypdf gradio
   ```

5. Mount Google Drive and update the dataset and model paths as required by the notebook.
6. Prepare the datasets and train the classifier, or load an existing compatible trained checkpoint.
7. Run the application cells and open the generated Gradio link.

**Note:** Trained model checkpoints are not assumed to be included in this repository. A compatible checkpoint must be available or generated through training. The original experiments were conducted in Google Colab using an NVIDIA T4 GPU.

## Limitations

- Classification is restricted to five predefined news categories.
- Long articles may be truncated by transformer models.
- The DistilBERT checkpoint was selected using the same evaluation split used to report accuracy; an independent test set is needed for a less biased estimate.
- Results are based on a single seed and relatively small evaluation samples.
- ROUGE measures textual overlap rather than factual correctness; abstractive summaries may introduce inaccuracies.

## Future Scope

- Add an Other/Uncertain classification option.
- Introduce an independent validation split and evaluate across multiple seeds.
- Evaluate on larger and more diverse datasets.
- Improve long-document summarization and factual consistency evaluation.
- Deploy the application permanently on Hugging Face Spaces.

## Authors

- **Patel Vraj Shaileshbhai**
- **Prajapati Bhargav Kamleshbhai**

B.Tech. in Information and Communication Technology  
Pandit Deendayal Energy University (PDEU), Gandhinagar

## Acknowledgements

Developed as an academic NLP project under the guidance of Dr. Rashmi Bhattad. The project uses publicly available datasets and pretrained models from Hugging Face.
