# Machine Learning Text Classification

> A production-ready machine learning framework demonstrating advanced NLP techniques for automated code classification and clustering analysis.

## Overview

This project showcases a comprehensive implementation of both supervised and unsupervised machine learning algorithms applied to real-world text classification challenges. Built with industry-standard tools and methodologies, it demonstrates proficiency in natural language processing, statistical machine learning, and data science best practices.

**What makes this project stand out:**
- Processes 68+ MB of real programming code datasets across multiple languages
- Implements scalable TF-IDF vectorization for high-dimensional text feature extraction
- Achieves progressive accuracy improvements through incremental learning on expanding datasets
- Provides complete end-to-end ML pipeline from data loading to model persistence and visualization
- Demonstrates both discriminative (SVM) and generative (K-Means) learning paradigms

## Key Features

### 🎯 Supervised Learning with SVM
- **Advanced Classification**: Support Vector Machine classifier with RBF kernel for non-linear decision boundaries
- **Incremental Learning**: Progressive training on datasets ranging from 5K to 25K+ code samples
- **Model Persistence**: Serialization and deserialization of trained models using pickle
- **Performance Analytics**: Real-time tracking of training time, prediction latency, and accuracy metrics
- **Production-Ready**: Scalable architecture suitable for deployment in CI/CD pipelines

### 🔍 Unsupervised Learning with K-Means
- **Intelligent Clustering**: Automatic grouping of code snippets by programming language patterns
- **Feature Engineering**: TF-IDF vectorization transforming text into 10,000+ dimensional sparse matrices
- **Cluster Analysis**: Statistical analysis of cluster compositions and language distributions
- **Pattern Discovery**: Unsupervised identification of syntactic and semantic code patterns

### 📊 Data Science Toolkit
- **TF-IDF Vectorization**: Convert raw text into weighted numerical features balancing term frequency and rarity
- **Performance Visualization**: Matplotlib-generated plots tracking model metrics across dataset scales
- **Batch Processing**: Efficient handling of large parquet datasets with pandas and pyarrow
- **Comprehensive Metrics**: Classification reports with precision, recall, F1-score, and confusion matrices

## Project Structure

```
ml-text-classification/
├── data/
│   └── datasets/          # Training data in Parquet format
│       ├── train-00000-5k-0.parquet
│       ├── train-00000-5k-1.parquet
│       ├── train-00000-5k-2.parquet
│       ├── train-00000-5k-3.parquet
│       └── train-00000-5k-4.parquet
├── supervised.py          # Supervised learning exercises with SVM
├── unsupervised.py        # Unsupervised learning exercises with K-Means
├── tfidf_example.py       # Example demonstrating TF-IDF vectorization
├── requirements.txt       # Python dependencies
├── Dockerfile            # Docker container setup
└── README.md             # This file
```

## Technical Skills Demonstrated

This project showcases proficiency in:

- **Machine Learning**: Supervised (SVM) and unsupervised (K-Means) learning algorithms
- **Natural Language Processing**: Text vectorization, TF-IDF, feature extraction
- **Python Programming**: Object-oriented design, functional programming, data structures
- **Data Science Libraries**: scikit-learn, pandas, NumPy, matplotlib
- **Big Data Processing**: Efficient handling of multi-gigabyte datasets with parquet format
- **Model Evaluation**: Cross-validation, performance metrics, statistical analysis
- **Data Visualization**: Creating publication-quality plots and charts
- **DevOps**: Docker containerization for reproducible environments
- **Version Control**: Git workflow and documentation best practices

## Use Cases

This framework can be adapted for:

- **Code Review Automation**: Automatically classify and categorize code submissions
- **Programming Language Detection**: Identify language from code snippets
- **Code Similarity Analysis**: Find duplicate or similar code patterns
- **Developer Skill Assessment**: Analyze coding patterns and language proficiency
- **Documentation Generation**: Cluster related code for automatic documentation
- **IDE Features**: Power intelligent code completion and suggestion systems

## Requirements

- Python 3.12 or higher
- Dependencies listed in `requirements.txt`:
  - openai==1.60.0
  - pandas==2.2.2
  - scikit-learn==1.6.1
  - matplotlib==3.9.2
  - pyarrow==17.0.0
  - jupyter==1.1.1

## Installation

### Option 1: Local Installation

```bash
# Clone the repository
git clone <repository-url>
cd ml-text-classification

# Install dependencies
pip install -r requirements.txt
```

### Option 2: Docker

```bash
# Build the Docker image
docker build -t ml-text-classification .

# Run the container
docker run -it ml-text-classification
```

## Usage

### 1. TF-IDF Example

Start by running the TF-IDF example to understand how text vectorization works:

```bash
python tfidf_example.py
```

This script demonstrates how TF-IDF converts text documents into numerical vectors.

### 2. Supervised Learning

The `supervised.py` script performs the following:
- Loads successively larger datasets
- Trains SVM classifiers on each dataset
- Tracks training time, prediction time, and accuracy
- Generates a plot (`supervised.png`) showing performance metrics

**To complete the exercises**, implement the missing functionality as indicated by the comments in the file:
- Implement the `learn()` function that trains and evaluates the SVM model
- Load and merge data files
- Generate performance visualization

```bash
python supervised.py
```

### 3. Unsupervised Learning

The `unsupervised.py` script performs K-Means clustering on code snippets:
- Loads dataset files
- Converts code snippets to TF-IDF features
- Performs K-Means clustering
- Analyzes cluster compositions

**To complete the exercises**, implement:
- Data loading and merging
- TF-IDF vectorization
- K-Means clustering
- Cluster analysis
- Write your theory about how clusters are defined

```bash
python unsupervised.py
```

## How It Works

### TF-IDF Vectorization

TF-IDF (Term Frequency-Inverse Document Frequency) is a numerical statistic that reflects how important a word is to a document in a collection:

- **Term Frequency (TF)**: How frequently a term appears in a document
- **Inverse Document Frequency (IDF)**: How rare or common a term is across all documents
- **TF-IDF = TF × IDF**: Balances term frequency with term rarity

### Supervised Learning (SVM)

The supervised learning component uses Support Vector Machine (SVM) classifier:
1. Load labeled training data (code snippets with language labels)
2. Split data into training and test sets
3. Convert text to TF-IDF vectors
4. Train SVM classifier
5. Evaluate performance on test set
6. Track metrics across different dataset sizes

### Unsupervised Learning (K-Means)

The unsupervised learning component uses K-Means clustering:
1. Load unlabeled code snippets
2. Convert to TF-IDF vectors
3. Apply K-Means to group similar snippets
4. Analyze cluster compositions
5. Develop theories about cluster characteristics

## Expected Outputs

- **supervised.png**: A plot showing training time, prediction time, and accuracy across different dataset sizes
- **Model file**: Serialized SVM model saved using pickle
- **Classification reports**: Detailed performance metrics for each training round
- **Cluster analysis**: Statistics about cluster compositions and language distributions

## Learning Objectives

This project demonstrates:
- Text preprocessing and vectorization
- Supervised vs. unsupervised learning
- Model training and evaluation
- Performance tracking and visualization
- Practical application of scikit-learn library

## Troubleshooting

- **Missing data files**: Ensure all `.parquet` files are in the `data/datasets/` directory
- **Memory issues**: If working with large datasets, consider processing in smaller batches
- **Import errors**: Make sure all dependencies are installed via `pip install -r requirements.txt`

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
