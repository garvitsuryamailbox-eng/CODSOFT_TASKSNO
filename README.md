# CodSoft Artificial Intelligence Internship - Project Repository

![AI Internship Banner](https://img.shields.io/badge/CodSoft-AI%20Internship-blue?style=for-the-badge&logo=python)
![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-green?style=for-the-badge&logo=python)
![Status-Completed](https://img.shields.io/badge/Tasks-3%2F3%20Completed-brightgreen?style=for-the-badge)

Welcome to the comprehensive submission repository for the **CodSoft Artificial Intelligence Internship**. This repository houses 3 end-to-end, production-grade AI projects complete with theoretical mathematical foundations, interactive CLIs, web frontends, and automated unit test suites.

---

## 📂 Repository Structure

```
CODSOFT_AI_INTERNSHIP/
├── Task_1_Rule_Based_Chatbot/
│   ├── chatbot_engine.py       # Core NLP pattern matcher, intent classifier, context manager
│   ├── knowledge_base.json     # Curated intents, regex patterns, entity templates, responses
│   ├── cli_chat.py             # Interactive terminal dialogue interface
│   ├── web_app.html            # Modern chat UI (single-file frontend with responsive design)
│   ├── test_chatbot.py         # Automated test suite for NLP matching and state transitions
│   └── README.md               # Task 1 documentation, NLP concepts, and demo guide
│
├── Task_2_TicTacToe_AI/
│   ├── tictactoe_engine.py     # Board representation, win condition evaluator, state space search
│   ├── minimax_agent.py        # Minimax algorithm with Alpha-Beta pruning & depth heuristics
│   ├── cli_game.py             # Rich interactive console game with colored board & AI depth analysis
│   ├── web_game.html           # Interactive HTML5/JS GUI with visual board & move breakdown
│   ├── test_tictactoe.py       # Formal correctness tests (proving unbeatability & optimal moves)
│   └── README.md               # Task 2 documentation, game theory math, and demo guide
│
├── Task_4_Recommendation_System/
│   ├── dataset.py              # Self-contained movie dataset (metadata, genres, ratings, user histories)
│   ├── content_based.py        # TF-IDF vectorizer + Cosine Similarity recommendation engine
│   ├── collaborative.py        # User-User & Item-Item collaborative filtering + SVD Matrix Factorization
│   ├── hybrid_recommender.py   # Unified hybrid recommendation engine with cold-start fallback
│   ├── evaluation.py           # Metrics computation (Precision@K, Recall@K, MAP@K, Cosine distance)
│   ├── cli_recommender.py      # Interactive recommendation engine CLI
│   ├── test_recommender.py     # Comprehensive recommender test suite
│   └── README.md               # Task 4 documentation, algorithm comparison, and demo guide
│
├── run_all_demos.py            # Master project launcher & interactive menu
├── requirements.txt            # Project dependencies (pure Python fallback supported)
└── README.md                   # Repository overview & internship submission guide
```

---

## 🌟 Selected Tasks Summary

### 🤖 [Task 1: Rule-Based Conversational Chatbot](Task_1_Rule_Based_Chatbot/README.md)
- **Domain**: Natural Language Processing (NLP) & Dialogue Systems.
- **Key Concepts**: Regex Tokenization, Levenshtein Edit-Distance Typo Tolerance, Multi-Turn Stateful Context Flow, Entity Extraction (Names, Order IDs), Lexicon Sentiment Polarity.
- **Interfaces**: Rich Terminal CLI (`cli_chat.py`) & Modern Web GUI (`web_app.html`).

### 🎮 [Task 2: Unbeatable Tic-Tac-Toe AI](Task_2_TicTacToe_AI/README.md)
- **Domain**: Game Theory & Adversarial Search.
- **Key Concepts**: Zero-Sum Game Tree, Depth-Penalized Minimax Decision Rule, Alpha-Beta Pruning Cutoff ($\alpha \ge \beta$), Multi-Tier Difficulty (Easy, Medium, Unbeatable).
- **Verification**: 200+ simulated games with **0% AI loss rate**.
- **Interfaces**: Colored Terminal Game (`cli_game.py`) & Interactive HTML5 GUI (`web_game.html`).

### 🎬 [Task 4: Movie Recommendation System](Task_4_Recommendation_System/README.md)
- **Domain**: Information Retrieval & Machine Learning.
- **Key Concepts**: 
  1. Content-Based Filtering with TF-IDF Vectorization and Cosine Similarity.
  2. Collaborative Filtering with Pearson Correlation and Matrix Factorization (Funk-SVD with Regularized SGD).
  3. Hybrid Fusion Engine with Cold-Start Fallback.
- **Evaluation**: Precision@3 = 100%, Recall@3 = 100%, SVD RMSE $\approx 0.36$.

---

## ⚡ Quick Start

### 1. Run All Tests
Execute all unit tests across all 3 tasks in one go:
```bash
python run_all_demos.py
```
*(Choose Option 1 to run the full test suite).*

### 2. Run Individual Tasks
- **Task 1 (Chatbot CLI)**: `python Task_1_Rule_Based_Chatbot/cli_chat.py`
- **Task 2 (Tic-Tac-Toe CLI)**: `python Task_2_TicTacToe_AI/cli_game.py`
- **Task 4 (Recommender CLI)**: `python Task_4_Recommendation_System/cli_recommender.py`

---

## 🎥 LinkedIn Presentation Video Scripts & Template

For each task you post on LinkedIn as required by CodSoft, here is a concise script and posting template:

```markdown
🚀 Excited to share my submission for the Artificial Intelligence Internship at @CODSOFT!

Over the course of this internship, I developed 3 core AI projects:
1. 🤖 Rule-Based Conversational AI with NLP, entity extraction & sentiment tracking.
2. 🎮 Unbeatable Tic-Tac-Toe AI built on Game Theory (Minimax with Alpha-Beta Pruning).
3. 🎬 Personalized Movie Recommendation Engine combining TF-IDF Content-Based and SVD Collaborative Filtering.

GitHub Repository: [Your GitHub Repo Link Here]

Special thanks to @CodSoft for this incredible learning experience!

#codsoft #internship #artificialintelligence #machinelearning #python #gametheory #nlp
```

---

## 📜 License
This repository is open-sourced under the MIT License for educational and portfolio demonstration purposes.
