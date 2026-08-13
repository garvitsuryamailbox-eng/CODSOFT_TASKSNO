# Task 2: Unbeatable Tic-Tac-Toe AI (Minimax & Alpha-Beta Pruning)

## 📌 Project Overview
A game-theory AI agent that plays Tic-Tac-Toe against human opponents using the **Minimax Decision Algorithm** optimized with **Alpha-Beta Pruning**. 

On **Unbeatable / Master Mode**, the AI is mathematically proven to be **impossible to defeat** (0% loss rate across any sequence of human moves).

This project is part of the **CodSoft Artificial Intelligence Internship**.

---

## 🧠 Algorithmic & Mathematical Foundation

### 1. The Minimax Principle
Tic-Tac-Toe is modeled as a 2-player, zero-sum, perfect-information deterministic game. The AI acts as **MAX** (maximizing payoff) and the opponent as **MIN** (minimizing payoff):

$$\text{Minimax}(s) = \begin{cases} 
\text{Utility}(s) & \text{if } \text{Terminal}(s) \\
\max_{a \in \text{Actions}(s)} \text{Minimax}(\text{Result}(s, a)) & \text{if Player}(s) = \text{MAX} \\
\min_{a \in \text{Actions}(s)} \text{Minimax}(\text{Result}(s, a)) & \text{if Player}(s) = \text{MIN}
\end{cases}$$

### 2. Depth-Adjusted Utility Function
To ensure the AI wins as swiftly as possible and delays any theoretical defeat:
$$\text{Utility}(s, \text{depth}) = \begin{cases}
+10 - \text{depth} & \text{if AI Wins} \\
-10 + \text{depth} & \text{if Human Wins} \\
0 & \text{if Draw}
\end{cases}$$

### 3. Alpha-Beta Pruning Optimization
Alpha-Beta pruning maintains two bounds during tree traversal:
- $\alpha$: Highest payoff found so far for MAX along the path.
- $\beta$: Lowest payoff found so far for MIN along the path.

$$\text{Prune branch when: } \alpha \ge \beta$$

This reduces average computational search complexity from $\mathcal{O}(b^d)$ down to $\mathcal{O}(b^{d/2})$, where $b$ is the branching factor and $d$ is search depth.

---

## 🕹️ Difficulty Modes

| Mode | Search Strategy | Human Win Feasibility |
| :--- | :--- | :--- |
| **Easy** | Uniform random legal move distribution | High |
| **Medium** | 1-Ply Tactical Search (immediate win/block) + 25% noise | Moderate |
| **Unbeatable** | Full Minimax Search + Alpha-Beta Pruning | **0% (Unbeatable)** |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+ (Pure Python standard library implementation, no third-party package dependencies required).

### Running the Terminal Game
```bash
python cli_game.py
```

### Running the Web Game Interface
Simply open `web_game.html` in any browser or run:
```bash
python -m http.server 8000
```
Then visit `http://localhost:8000/web_game.html`.

### Running Formal Tests & Simulation
```bash
python -m unittest test_tictactoe.py
```
*(Includes 200 automated game simulations validating 0 AI losses).*

---

## 🎥 LinkedIn Presentation Guide & Script

**Title**: *Building an Unbeatable Tic-Tac-Toe AI Agent using Minimax & Alpha-Beta Pruning | CodSoft AI Internship*

**Suggested Script (1-2 mins)**:
> *"Hello everyone! For Task 2 of my CodSoft Artificial Intelligence Internship, I engineered an unbeatable game-playing AI for Tic-Tac-Toe.*
> 
> *The AI implements game theory fundamentals through the Minimax decision rule with Alpha-Beta pruning, cutting branch evaluations by more than 50% without sacrificing optimality.*
> 
> *I integrated depth-penalized utility scoring so the AI consistently chooses the fastest path to victory. I built an interactive CLI with state metrics, a modern web GUI, and ran an empirical test suite over 200 games with a 0% AI defeat rate.*
> 
> *Thanks to @CodSoft for this opportunity to explore algorithmic game theory!"*

**Hashtags**: `#codsoft #artificialintelligence #gametheory #minimax #python #internship`
