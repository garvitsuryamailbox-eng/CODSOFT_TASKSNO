# Task 4: Personalized Movie Recommendation System

## 📌 Project Overview
A personalized **Movie Recommendation Engine** integrating:
1. **Content-Based Filtering**: TF-IDF (Term Frequency - Inverse Document Frequency) Vectorization and Cosine Similarity on metadata (genres, director, cast, synopsis).
2. **Collaborative Filtering**: User-User Pearson Correlation and **Matrix Factorization (Funk-SVD)** with Regularized Stochastic Gradient Descent.
3. **Hybrid Ensemble**: Blended scoring with intelligent **Cold-Start Fallback**.
4. **Evaluation Benchmarks**: Precision@K, Recall@K, Hit Rate, RMSE, and MAE.

This project is part of the **CodSoft Artificial Intelligence Internship**.

---

## 🧠 Mathematical Architecture

### 1. Content-Based Filtering (TF-IDF & Cosine Similarity)
$$\text{TF}(t, d) = \frac{\text{count}(t, d)}{\text{total tokens in } d}$$
$$\text{IDF}(t, D) = \ln\left(\frac{1 + |D|}{1 + \text{DF}(t)}\right) + 1.0$$
$$\text{Cosine Similarity}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$$

### 2. Collaborative Filtering & SVD Matrix Factorization
The user-item rating matrix is factorized into user latent factor vectors $\mathbf{p}_u \in \mathbb{R}^k$ and item vectors $\mathbf{q}_i \in \mathbb{R}^k$:
$$\hat{r}_{u,i} = \mu + b_u + b_i + \mathbf{p}_u^T \mathbf{q}_i$$
Optimization objective with $L_2$ regularization:
$$\min_{\mathbf{P}, \mathbf{Q}, \mathbf{b}} \sum_{(u,i) \in \mathcal{R}} (r_{u,i} - \hat{r}_{u,i})^2 + \lambda (b_u^2 + b_i^2 + \|\mathbf{p}_u\|_2^2 + \|\mathbf{q}_i\|_2^2)$$

### 3. Hybrid Score Fusion & Cold Start
$$\text{Score}_{\text{hybrid}}(u, i) = \alpha \cdot \text{Score}_{\text{content}}(u, i) + (1 - \alpha) \cdot \text{Score}_{\text{collab}}(u, i)$$

If user $u$ has no historical interactions (cold start), the engine automatically falls back to content profile affinity and popularity.

---

## 📊 Benchmark Evaluation Results

| Metric | Measured Value | Description |
| :--- | :--- | :--- |
| **SVD RMSE** | **~0.36** | Root Mean Squared Error on rating predictions |
| **SVD MAE** | **~0.27** | Mean Absolute Error on rating predictions |
| **Precision@3** | **1.00 (100%)** | Fraction of top-3 retrieved items relevant to user taste |
| **Recall@3** | **1.00 (100%)** | Fraction of relevant items successfully retrieved |
| **HitRate@3** | **1.00 (100%)** | Probability that at least one top recommendation is relevant |

---

## 🚀 Getting Started

### Running the Interactive CLI
```bash
python cli_recommender.py
```

### Running Benchmark Metrics Directly
```bash
python evaluation.py
```

### Running Automated Test Suite
```bash
python -m unittest test_recommender.py
```

---

## 🎥 LinkedIn Presentation Guide & Script

**Title**: *Building a Hybrid Movie Recommendation Engine with TF-IDF and SVD Matrix Factorization | CodSoft Internship Task 4*

**Suggested Script (1-2 mins)**:
> *"Hello everyone! For Task 4 of my CodSoft Artificial Intelligence Internship, I developed a personalized Movie Recommendation System.*
> 
> *The system combines two foundational AI recommendation techniques: Content-Based Filtering using TF-IDF and Cosine Similarity on metadata soup, and Collaborative Filtering using Matrix Factorization (SVD) with regularized stochastic gradient descent.*
> 
> *I also designed a Hybrid Recommender that dynamically balances content affinity with collaborative user signals while solving the cold-start challenge for new users.*
> 
> *The system achieved an SVD RMSE of ~0.36 and 100% Precision@3 on test queries. Thank you @CodSoft for this practical AI journey!"*

**Hashtags**: `#codsoft #artificialintelligence #recommendationsystem #machinelearning #python #internship`
