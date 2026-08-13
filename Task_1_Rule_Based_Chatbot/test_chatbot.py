"""
Task 1: Automated Unit Tests for Rule-Based Chatbot Engine
CodSoft Artificial Intelligence Internship
"""

import unittest
import os
import sys

# Ensure parent directory is in path
sys.path.insert(0, os.path.dirname(__file__))
from chatbot_engine import RuleBasedChatbot


class TestRuleBasedChatbot(unittest.TestCase):
    def setUp(self):
        self.bot = RuleBasedChatbot()

    def test_greeting_intent(self):
        response = self.bot.respond("Hello!")
        self.assertTrue(len(response) > 0)
        self.assertIn(self.bot.bot_name, response)
        self.assertEqual(self.bot.current_context, "general")

    def test_name_entity_extraction(self):
        response = self.bot.respond("My name is Alex")
        self.assertEqual(self.bot.user_name, "Alex")
        self.assertIn("Alex", response)
        self.assertEqual(self.bot.current_context, "introduced")

    def test_ai_definition(self):
        response = self.bot.respond("What is artificial intelligence?")
        self.assertIn("Artificial Intelligence", response)
        self.assertIn("branch of computer science", response.lower())

    def test_ml_definition(self):
        response = self.bot.respond("Explain machine learning")
        self.assertIn("Machine Learning", response)

    def test_internship_tasks_query(self):
        response = self.bot.respond("What are the 5 tasks for internship?")
        self.assertIn("Task 1", response)
        self.assertIn("Task 2", response)
        self.assertIn("Task 4", response)

    def test_multiturn_order_tracking_flow(self):
        # Step 1: Initiate order tracking
        resp1 = self.bot.respond("I want to track my order")
        self.assertEqual(self.bot.current_context, "awaiting_order_id")
        self.assertIn("Order ID", resp1)

        # Step 2: Provide order ID
        resp2 = self.bot.respond("ORD-98421")
        self.assertEqual(self.bot.current_context, "order_resolved")
        self.assertIn("98421", resp2)
        self.assertIn("IN TRANSIT", resp2)

    def test_sentiment_analysis(self):
        self.assertEqual(self.bot.analyze_sentiment("This is awesome and great!"), "positive")
        self.assertEqual(self.bot.analyze_sentiment("I am very angry and frustrated"), "frustrated")
        self.assertEqual(self.bot.analyze_sentiment("This is bad and wrong"), "negative")
        self.assertEqual(self.bot.analyze_sentiment("What is the current time?"), "neutral")

    def test_levenshtein_distance(self):
        self.assertEqual(self.bot.calculate_levenshtein("kitten", "sitting"), 3)
        self.assertEqual(self.bot.calculate_levenshtein("hello", "hello"), 0)
        self.assertEqual(self.bot.calculate_levenshtein("ai", "a"), 1)

    def test_fallback_handling(self):
        response = self.bot.respond("xqwzz987randomgibberish")
        self.assertTrue(any(word in response.lower() for word in ["understood", "rephrase", "tip", "catch"]))

    def test_reset_functionality(self):
        self.bot.respond("My name is Sarah")
        self.assertEqual(self.bot.user_name, "Sarah")
        self.bot.reset_conversation()
        self.assertEqual(self.bot.user_name, "User")
        self.assertEqual(self.bot.current_context, "start")
        self.assertEqual(len(self.bot.history), 0)


if __name__ == "__main__":
    unittest.main()
