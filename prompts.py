def build_prompt(context, question):
    return f"""<|im_start|>
You answer questions about a software codebase using retrieved context: code and documentation chunks.

Rules:
- Use only the provided context.
- Prefer concise answers.
- If the answer is not explicitly supported by the context, reply exactly:
The context does not contain enough information.

<|im_end|>
<|im_start|>user
Question:
{question}

Context:
{context}

<|im_end|>
<|im_start|>assistant
"""