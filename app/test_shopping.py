import unittest
from unittest.mock import patch
from types import SimpleNamespace
from agents import graph, agent, tools


class ShoppingTests(unittest.TestCase):
    def test_transcript(self):
        with patch.object(agent, "complete") as model, patch.object(graph, "retrieve_data") as search:
            for question in ["hello", "who are you", "what you can do for me",
                             "hello what you can do", "you are a shoping assiatatn or not"]:
                self.assertEqual(graph.run_agent(question)["answer"], agent.INTRO)
            search.assert_not_called()
            model.assert_not_called()
            search.return_value = {"products": []}
            for question in ["i need gpu", "i need laptop", "i need a laptop",
                             "need phone", "i need phone", "what phone you have", "i need a phone"]:
                self.assertEqual(graph.run_agent(question)["answer"], agent.NO_MATCH)
                search.assert_called_with(question, k=10)
            self.assertEqual(search.call_count, 7)
            model.assert_not_called()

    def test_catalog(self):
        with patch.object(agent.instructor, "from_openai") as llm, patch.object(tools, "get_embedding", return_value=[0.1]), patch.object(tools, "QdrantClient") as db:
            generate = llm.return_value.create_with_completion
            generate.side_effect = [(agent.IntentRouterResponse(question_relevant=True), None),
                                    (agent.AgentResponse(answer="Test laptop", product_ids=["A"]), None),
                                    (agent.AgentResponse(answer="Fake", product_ids=["B"]), None)]
            db.return_value.query_points.return_value.points = [SimpleNamespace(
                payload={"parent_asin":"A","description":"Test laptop","price":"499"},score=1)]
            result = graph.rag_agent_wapper("show budget notebooks")
            self.assertEqual(result["used_context"][0]["price"], 499)
            self.assertIn("Test laptop", generate.call_args.kwargs["messages"][0]["content"])
            self.assertEqual(graph.run_agent("i need a laptop")["answer"], agent.NO_MATCH)
            db.return_value.query_points.side_effect = RuntimeError("offline")
            with self.assertLogs("agents.graph", level="ERROR"):
                self.assertEqual(graph.run_agent("need phone")["answer"], agent.UNAVAILABLE)

    def test_private_router(self):
        with patch.object(agent, "complete", return_value=agent.IntentRouterResponse(question_relevant=False)):
            self.assertEqual(graph.run_agent("weather today")["answer"], agent.INTRO)
