
import unittest
import json

from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.agent import run_agent


# ==========================================
# SIMULATION DES REPONSES DU LLM
# ==========================================

def make_response(content=None, calls=None):

    message = SimpleNamespace(
        content=content,
        tool_calls=calls or []
    )

    choice = SimpleNamespace(
        message=message,
        finish_reason=(
            "tool_calls" if calls else "stop"
        )
    )

    return SimpleNamespace(
        choices=[choice],
        model="qwen3:1.7b"
    )


def make_call(name, arguments, call_id="call_1"):

    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(
            name=name,
            arguments=json.dumps(arguments)
        )
    )


# ==========================================
# TESTS
# ==========================================

class TestAgentLoop(unittest.TestCase):

    @patch("src.agent.request_model")
    def test_without_tools(self, mock_model):

        mock_model.return_value = make_response(
            content="Bonjour !"
        )

        result = run_agent(
            "Bonjour",
            client=Mock()
        )

        self.assertEqual(
            result["reponse"],
            "Bonjour !"
        )

        self.assertEqual(
            result["appels_outils"],
            []
        )

        self.assertEqual(
            result["nombre_appels_llm"],
            1
        )

    @patch("src.agent.request_model")
    def test_tool_execution(self, mock_model):

        call = make_call(
            "get_recommendation",
            {
                "duration_minutes": 120,
                "energy_kwh": 0.8
            }
        )

        mock_model.side_effect = [
            make_response(calls=[call]),
            make_response(
                content="Lance ta machine à 14h."
            )
        ]

        executor = Mock(return_value=json.dumps({
            "succes": True,
            "resultat": {
                "meilleur_creneau": {
                    "debut": "14:00"
                }
            }
        }))

        result = run_agent(
            "Quand lancer ma machine ?",
            client=Mock(),
            executor=executor
        )

        self.assertEqual(
            result["nombre_appels_llm"],
            2
        )

        self.assertEqual(
            len(result["appels_outils"]),
            1
        )

        executor.assert_called_once()

        self.assertEqual(
            result["reponse"],
            "Lance ta machine à 14h."
        )

        messages = (
            mock_model.call_args.kwargs["messages"]
        )

        self.assertEqual(
            messages[-1]["role"],
            "tool"
        )

        self.assertEqual(
            messages[-1]["tool_call_id"],
            call.id
        )

    @patch("src.agent.request_model")
    def test_unknown_tool(self, mock_model):

        call = make_call(
            "unknown_tool",
            {}
        )

        mock_model.side_effect = [
            make_response(calls=[call]),
            make_response(
                content="Outil indisponible."
            )
        ]

        executor = Mock()

        result = run_agent(
            "Utilise un outil inconnu.",
            client=Mock(),
            executor=executor
        )

        executor.assert_not_called()

        self.assertFalse(
            result["appels_outils"][0]
            ["resultat"]["succes"]
        )

    @patch("src.agent.request_model")
    def test_cache(self, mock_model):

        call1 = make_call(
            "get_carbon_forecast",
            {"hours": 3},
            "call_1"
        )

        call2 = make_call(
            "get_carbon_forecast",
            {"hours": 3},
            "call_2"
        )

        mock_model.side_effect = [
            make_response(calls=[call1]),
            make_response(calls=[call2]),
            make_response(content="Prévisions obtenues.")
        ]

        executor = Mock(
            return_value='{"succes": true}'
        )

        result = run_agent(
            "Donne-moi les prévisions.",
            client=Mock(),
            executor=executor
        )

        executor.assert_called_once()

        self.assertEqual(
            len(result["appels_outils"]),
            2
        )

        self.assertTrue(
            result["appels_outils"][1]["cache"]
        )

    @patch("src.agent.request_model")
    def test_maximum_rounds(self, mock_model):

        call = make_call(
            "get_carbon_forecast",
            {"hours": 3}
        )

        mock_model.return_value = make_response(
            calls=[call]
        )

        executor = Mock(
            return_value='{"succes": true}'
        )

        result = run_agent(
            "Prévisions carbone",
            client=Mock(),
            executor=executor,
            max_rounds=3
        )

        self.assertEqual(
            result["nombre_appels_llm"],
            4
        )

        self.assertEqual(
            result["statut"],
            "limite"
        )

    @patch("src.agent.request_model")
    def test_history(self, mock_model):

        mock_model.return_value = make_response(
            content="Merci pour ces précisions."
        )

        history = [
            {
                "role": "user",
                "content": "Quand lancer ma machine ?"
            },
            {
                "role": "assistant",
                "content": "Quelle durée ?"
            }
        ]

        result = run_agent(
            "Deux heures.",
            history=history,
            client=Mock()
        )

        self.assertEqual(
            len(result["historique"]),
            4
        )

        messages = (
            mock_model.call_args.kwargs["messages"]
        )

        self.assertEqual(
            messages[2]["content"],
            "Quelle durée ?"
        )

        self.assertEqual(
            messages[3]["content"],
            "Deux heures."
        )

    @patch("src.agent.request_model")
    def test_no_tools_allowed(self, mock_model):

        call = make_call(
            "get_weather",
            {
                "city": "Belfort",
                "hours": 6
            }
        )

        mock_model.return_value = make_response(
            calls=[call]
        )

        executor = Mock()

        result = run_agent(
            "Quelle sera la météo ?",
            tools=[],
            client=Mock(),
            executor=executor
        )

        executor.assert_not_called()

        self.assertEqual(
            result["statut"],
            "limite"
        )


if __name__ == "__main__":
    unittest.main()
