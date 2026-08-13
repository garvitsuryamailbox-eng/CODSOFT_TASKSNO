"""
Task 1: Rule-Based Conversational Chatbot Engine
CodSoft Artificial Intelligence Internship

Features:
- Regex-based Pattern Matching & Intent Classification
- Multi-Turn Context & State Management
- Entity Extraction (Names, Order IDs, Emails, Numbers)
- Lexicon-Based Sentiment Polarity Analyzer
- Levenshtein-Distance Fuzzy Matching for Typo Resilience
- Dynamic Variable Interpolation and Fallback Handling
"""

import json
import re
import random
import os
from typing import Dict, List, Any, Optional, Tuple


class RuleBasedChatbot:
    """
    A robust rule-based conversational AI engine utilizing pattern matching,
    intent classification, entity extraction, and stateful dialog tracking.
    """

    def __init__(self, knowledge_base_path: Optional[str] = None):
        self.bot_name = "NexusAI"
        self.user_name = "User"
        self.current_context = "start"
        self.entities: Dict[str, Any] = {}
        self.history: List[Dict[str, str]] = []
        self.sentiment_history: List[str] = []
        self.intents: List[Dict[str, Any]] = []
        self.fallbacks: List[str] = []
        self.synonyms: Dict[str, List[str]] = {}

        if knowledge_base_path and os.path.exists(knowledge_base_path):
            self.load_knowledge_base(knowledge_base_path)
        else:
            default_path = os.path.join(os.path.dirname(__file__), "knowledge_base.json")
            if os.path.exists(default_path):
                self.load_knowledge_base(default_path)
            else:
                self._load_fallback_knowledge()

    def load_knowledge_base(self, filepath: str) -> None:
        """Loads and compiles regex patterns from the knowledge base JSON."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.bot_name = data.get("bot_name", "NexusAI")
        self.synonyms = data.get("synonyms", {})
        self.fallbacks = data.get("fallbacks", ["I am not sure I understand. Can you rephrase?"])
        self.intents = []

        for item in data.get("intents", []):
            compiled_patterns = []
            for pattern_str in item.get("patterns", []):
                try:
                    compiled = re.compile(pattern_str, re.IGNORECASE)
                    compiled_patterns.append(compiled)
                except re.error:
                    pass
            item["_compiled_patterns"] = compiled_patterns
            self.intents.append(item)

        # Sort intents by priority descending
        self.intents.sort(key=lambda x: x.get("priority", 0), reverse=True)

    def _load_fallback_knowledge(self) -> None:
        """Fallback inline knowledge base in case JSON is not available."""
        self.fallbacks = [
            "I'm not quite sure I follow. Could you try rephrasing that?",
            "I didn't catch that. Feel free to ask about AI concepts or internship tasks!"
        ]
        self.intents = [
            {
                "tag": "greeting",
                "patterns": ["^(hello|hi|hey)"],
                "_compiled_patterns": [re.compile(r"^(hello|hi|hey)", re.IGNORECASE)],
                "responses": ["Hello! I am {bot_name}. How can I help you today?"],
                "priority": 10
            }
        ]

    # --------------------------------------------------------------------------
    # Natural Language Processing & Preprocessing
    # --------------------------------------------------------------------------
    def preprocess_text(self, text: str) -> str:
        """Cleans, lowercases, and normalizes input text."""
        text = text.strip().lower()
        text = re.sub(r"[^\w\s\-#]", "", text)
        return text

    def analyze_sentiment(self, text: str) -> str:
        """
        Rule-based lexicon sentiment analyzer.
        Returns: 'positive', 'negative', 'frustrated', or 'neutral'.
        """
        text_lower = text.lower()
        frustrated_words = ["angry", "mad", "broken", "stupid", "hate", "terrible", "worst", "horrible", "annoyed", "useless"]
        positive_words = ["great", "awesome", "good", "love", "smart", "helpful", "amazing", "cool", "wonderful", "excellent", "thanks", "thank"]
        negative_words = ["bad", "wrong", "fail", "error", "confused", "sad", "disappointed", "poor"]

        if any(w in text_lower for w in frustrated_words):
            return "frustrated"
        elif any(w in text_lower for w in positive_words):
            return "positive"
        elif any(w in text_lower for w in negative_words):
            return "negative"
        return "neutral"

    def calculate_levenshtein(self, s1: str, s2: str) -> int:
        """Calculates edit distance between two strings for typo tolerance."""
        if len(s1) < len(s2):
            return self.calculate_levenshtein(s2, s1)
        if len(s2) == 0:
            return len(s1)

        previous_row = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row

        return previous_row[-1]

    def fuzzy_match_token(self, token: str, candidates: List[str], max_distance: int = 1) -> Optional[str]:
        """Returns candidate if token is within max_distance Levenshtein edits."""
        if len(token) <= 2:
            return token if token in candidates else None
        for cand in candidates:
            if self.calculate_levenshtein(token, cand) <= max_distance:
                return cand
        return None

    # --------------------------------------------------------------------------
    # Intent Matching & Entity Extraction
    # --------------------------------------------------------------------------
    def match_intent(self, text: str) -> Tuple[Optional[Dict[str, Any]], Dict[str, str]]:
        """
        Matches preprocessed text against compiled regex patterns and context requirements.
        Returns: (matched_intent_dict, extracted_entities_dict)
        """
        cleaned = self.preprocess_text(text)
        extracted: Dict[str, str] = {}

        # 1. First pass: Match intents requiring current context
        for intent in self.intents:
            req_context = intent.get("required_context")
            if req_context and req_context == self.current_context:
                for pat in intent.get("_compiled_patterns", []):
                    match = pat.search(text) or pat.search(cleaned)
                    if match:
                        if match.groups():
                            entity_name = intent.get("extract_entity", "extracted_value")
                            extracted[entity_name] = match.group(1).strip()
                        return intent, extracted

        # 2. Second pass: Match general intents (no required context)
        for intent in self.intents:
            if intent.get("required_context"):
                continue

            for pat in intent.get("_compiled_patterns", []):
                match = pat.search(text) or pat.search(cleaned)
                if match:
                    if match.groups():
                        entity_name = intent.get("extract_entity", "user_name")
                        val = match.group(1).strip().capitalize()
                        extracted[entity_name] = val
                        extracted["extracted_name"] = val
                    return intent, extracted

        # 3. Third pass: Synonym / Token matching
        tokens = cleaned.split()
        for token in tokens:
            for canonical, variants in self.synonyms.items():
                if token in variants or (len(token) > 3 and self.fuzzy_match_token(token, variants)):
                    for intent in self.intents:
                        if intent.get("tag") == canonical or intent.get("tag") == f"{canonical}_definition":
                            return intent, extracted

        return None, extracted

    # --------------------------------------------------------------------------
    # Response Generation
    # --------------------------------------------------------------------------
    def respond(self, user_input: str) -> str:
        """
        Processes a user message and returns the chatbot's generated response.
        Updates internal dialog context, entity state, and conversation log.
        """
        if not user_input or not user_input.strip():
            return "I'm listening! Please type your question or message."

        sentiment = self.analyze_sentiment(user_input)
        self.sentiment_history.append(sentiment)

        matched_intent, extracted_entities = self.match_intent(user_input)

        # Update entity store
        if "user_name" in extracted_entities:
            self.user_name = extracted_entities["user_name"]
            self.entities["user_name"] = self.user_name
        if "extracted_name" in extracted_entities:
            self.user_name = extracted_entities["extracted_name"]
            self.entities["user_name"] = self.user_name
        for k, v in extracted_entities.items():
            self.entities[k] = v

        if matched_intent:
            if "context_set" in matched_intent:
                self.current_context = matched_intent["context_set"]

            responses = matched_intent.get("responses", [])
            raw_response = random.choice(responses) if responses else "Understood."
        else:
            raw_response = random.choice(self.fallbacks)

        format_dict = {
            "bot_name": self.bot_name,
            "user_name": self.user_name if self.user_name else "friend",
            "user_input": user_input.strip(),
            "sentiment": sentiment,
            **self.entities
        }

        final_response = raw_response
        for key, val in format_dict.items():
            final_response = final_response.replace(f"{{{key}}}", str(val))

        self.history.append({
            "user": user_input,
            "bot": final_response,
            "sentiment": sentiment,
            "context": self.current_context,
            "intent": matched_intent.get("tag") if matched_intent else "fallback"
        })

        return final_response

    def reset_conversation(self) -> None:
        """Resets the state of the chatbot."""
        self.user_name = "User"
        self.current_context = "start"
        self.entities.clear()
        self.history.clear()
        self.sentiment_history.clear()

    def get_stats(self) -> Dict[str, Any]:
        """Returns conversation analytics and metrics."""
        return {
            "total_turns": len(self.history),
            "current_context": self.current_context,
            "extracted_entities": self.entities,
            "sentiment_breakdown": {
                "positive": self.sentiment_history.count("positive"),
                "neutral": self.sentiment_history.count("neutral"),
                "negative": self.sentiment_history.count("negative"),
                "frustrated": self.sentiment_history.count("frustrated"),
            }
        }
