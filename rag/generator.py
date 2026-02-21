from transformers import pipeline


class Generator:
    def __init__(self):
        self.generator = pipeline(
            "text-generation",
            model="distilgpt2"
        )

    def generate(self, context, question):
        prompt = f"""
Context:
{context}

Question: {question}

Provide a concise 2-3 sentence analytical answer summarizing the main concerns and sentiment.
"""

        result = self.generator(
            prompt,
            max_new_tokens=120,        # generate only new text
            do_sample=True,            # avoid deterministic looping
            temperature=0.7,           # moderate creativity
            top_p=0.9,                 # nucleus sampling
            repetition_penalty=1.2     # reduce looping
        )

        generated_text = result[0]["generated_text"]

        # Remove the prompt from the output
        answer = generated_text.replace(prompt, "").strip()

        return answer