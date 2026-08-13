# Task 1: Rule-Based Conversational AI Chatbot

## 📌 Project Overview
An intelligent, production-ready rule-based conversational AI engine built with **Natural Language Processing (NLP)** principles, regex pattern matching, entity extraction, stateful multi-turn dialog tracking, and sentiment analysis.

This project is part of the **CodSoft Artificial Intelligence Internship**.

---

## 🎯 Core Features & Architecture

```
User Input
    │
    ▼
[Text Normalization & Preprocessing] ── (Lowercasing, Punctuation Filtering)
    │
    ▼
[Sentiment Analyzer] ──────────────── (Positive, Neutral, Negative, Frustrated)
    │
    ▼
[Context-Aware Pattern Matcher] ───── (Regex Priority Matcher & Levenshtein Distance)
    │
    ├──> 1. Matches active multi-turn context (e.g., awaiting Order ID)
    ├──> 2. Matches general intent knowledge base (JSON)
    └──> 3. Fuzzy synonym lookup
    │
    ▼
[Entity Extractor] ────────────────── (Names, Order IDs, Email addresses)
    │
    ▼
[Template Formatter & Generator] ──── (Dynamic Variable Interpolation)
    │
    ▼
Final Bot Response & State Update
```

1. **Rule & Regex Pattern Engine**: High-performance compiled regular expressions with word boundary handling and priority scoring.
2. **Stateful Multi-Turn Context Manager**: Maintains conversation state across multiple turns (e.g. initiating an order inquiry $\to$ awaiting ID $\to$ returning shipment status).
3. **Named Entity Recognition (NER)**: Automatically extracts user names, order IDs, and numeric tokens.
4. **Sentiment Polarity Analyzer**: Detects emotional tone to customize responses.
5. **Typo Resilience**: Uses Levenshtein edit distance for fuzzy keyword matching.
6. **Dual Interfaces**:
   - Interactive Rich Terminal CLI (`cli_chat.py`)
   - Modern Responsive Web UI (`web_app.html`)

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+ (No external pip dependencies required; works out of the box with standard library)

### Running the Terminal Chatbot
```bash
python cli_chat.py
```

### Running the Web Interface
Simply open `web_app.html` in any web browser, or launch a local server:
```bash
python -m http.server 8000
```
Then visit `http://localhost:8000/web_app.html`.

### Running Automated Tests
```bash
python -m unittest test_chatbot.py
```

---

## 📊 Sample Conversation & Capabilities

```text
User > Hello there!
NexusAI: Hello User! I am NexusAI, your intelligent AI assistant. How can I help you today?

User > My name is Dev
NexusAI: Pleased to meet you, Dev! I have remembered your name. What can I do for you?

User > What is machine learning?
NexusAI: Machine Learning (ML) is a subset of AI where algorithms learn patterns from data and improve their performance over time without being explicitly programmed for every scenario.

User > Track my order
NexusAI: I can help you track your order! Please provide your Order ID (format: ORD-XXXXX, e.g., ORD-10492).

User > ORD-88192
NexusAI: 📦 Order #88192: Status: [IN TRANSIT]. Expected delivery: within 2 business days. Courier: FastTrack Logistics.
```

---

## 🎥 LinkedIn Presentation Guide & Script

**Title**: *Developing an NLP Rule-Based Conversational AI Engine | CodSoft Internship Task 1*

**Suggested Script (1-2 mins)**:
> *"Hello everyone! Today, as part of my Artificial Intelligence Internship at CodSoft, I am presenting Task 1: A Rule-Based Conversational Chatbot Engine.*
> 
> *Instead of simple hardcoded string matching, I built a modular NLP engine featuring regex pattern matching, entity extraction for names and tracking IDs, and stateful multi-turn dialog tracking.*
> 
> *The engine includes real-time sentiment analysis and Levenshtein edit distance for typo tolerance. I also developed both an interactive CLI and a modern web interface.*
> 
> *All unit tests achieved 100% pass rate. Thank you @CodSoft for this practical learning experience!"*

**Hashtags**: `#codsoft #artificialintelligence #internship #nlp #python #chatbot`
