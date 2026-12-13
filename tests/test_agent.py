
import unittest

from unittest.mock import Mock, patch
from datetime import datetime
from zoneinfo import ZoneInfo

from src.agent import (
    build_messages,
    create_client,
    request_model,
    OUTILS
)


class TestAgent(unittest.TestCase):

    # ==========================================
    # TEST 1 : Construction des messages
    # ==========================================

    def test_build_messages(self):

        messages = build_messages(
            "Quelle sera la météo ?"
        )

        self.assertEqual(len(messages), 2)

        self.assertEqual(
            messages[0]["role"],
            "system"
        )

        self.assertEqual(
            messages[1]["role"],
            "user"
        )

        self.assertEqual(
            messages[1]["content"],
            "Quelle sera la météo ?"
        )

    # ==========================================
    # TEST 2 : Question vide
    # ==========================================

    def test_empty_question(self):

        with self.assertRaises(ValueError):

            build_messages("")

    # ==========================================
    # TEST 3 : Date dans le prompt système
    # ==========================================

    def test_date_in_prompt(self):

        now = datetime(
            2026, 12, 13, 12, 0,
            tzinfo=ZoneInfo("Europe/Paris")
        )

        messages = build_messages(
            "Bonjour",
            now=now
        )

        self.assertIn(
            "2026-12-13",
            messages[0]["content"]
        )

    # ==========================================
    # TEST 4 : Configuration du client Ollama
    # ==========================================

    @patch("src.agent.OpenAI")
    def test_ollama_client(self, mock_openai):

        create_client()

        arguments = mock_openai.call_args.kwargs

        self.assertEqual(
            arguments["api_key"],
            "ollama"
        )

        self.assertIn(
            "11434",
            arguments["base_url"]
        )

        mock_openai.assert_called_once()

    # ==========================================
    # TEST 5 : Vérification des outils
    # ==========================================

    def test_available_tools(self):

        names = {
            tool["function"]["name"]
            for tool in OUTILS
        }

        self.assertEqual(
            names,
            {
                "get_carbon_forecast",
                "get_recommendation",
                "get_weather"
            }
        )

    # ==========================================
    # TEST 6 : Requête avec outils
    # ==========================================

    def test_request_with_tools(self):

        client = Mock()

        messages = build_messages(
            "Météo à Belfort"
        )

        request_model(
            messages,
            client=client
        )

        arguments = (
            client.chat.completions.create
            .call_args.kwargs
        )

        self.assertEqual(
            arguments["tools"],
            OUTILS
        )

        self.assertEqual(
            arguments["tool_choice"],
            "auto"
        )

        self.assertEqual(
            arguments["messages"],
            messages
        )

        client.chat.completions.create.assert_called_once()

    # ==========================================
    # TEST 7 : Requête sans outils
    # ==========================================

    def test_request_without_tools(self):

        client = Mock()

        messages = build_messages(
            "Bonjour"
        )

        request_model(
            messages,
            tools=[],
            client=client
        )

        arguments = (
            client.chat.completions.create
            .call_args.kwargs
        )

        self.assertNotIn(
            "tools",
            arguments
        )

        self.assertNotIn(
            "tool_choice",
            arguments
        )

        self.assertEqual(
            arguments["messages"],
            messages
        )


if __name__ == "__main__":
    unittest.main()
