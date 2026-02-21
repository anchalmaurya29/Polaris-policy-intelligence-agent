# ============================================
# Policy Agent Orchestrator
# Routes user query to correct tool
# ============================================

class PolicyAgent:

    def __init__(self, sentiment_tool, topic_tool, rag_tool):
        self.sentiment_tool = sentiment_tool
        self.topic_tool = topic_tool
        self.rag_tool = rag_tool

    def route(self, query, context):
        query_lower = query.lower()

        if "sentiment" in query_lower:
            return self.sentiment_tool.run(context["predictions"])

        elif "topic" in query_lower:
            return self.topic_tool.run(context["topics"])

        else:
            return self.rag_tool.run(
                context["generator"],
                context["retrieval_context"],
                query
            )