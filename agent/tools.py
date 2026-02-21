# ============================================
# Agent Tools
# Each tool encapsulates one capability
# ============================================

class SentimentTool:
    def run(self, predictions):
        total = len(predictions)
        positive = sum(1 for p in predictions if p == 4)
        negative = sum(1 for p in predictions if p == 0)

        return {
            "positive_percent": round((positive / total) * 100, 2),
            "negative_percent": round((negative / total) * 100, 2),
            "total_samples": total
        }


class TopicTool:
    def run(self, topics):
        return {
            f"Topic_{i+1}": topic
            for i, topic in enumerate(topics)
        }


class RAGTool:
    def run(self, generator, context, question):
        return generator.generate(context, question)