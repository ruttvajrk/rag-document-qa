"""
prompts.py
----------
The answer prompt, written as a LangChain ChatPromptTemplate.

Using a template (instead of gluing strings together) keeps the instructions and
the variables separate: retrieved text can contain curly braces or anything else
and is only ever inserted as a variable, never parsed as part of the template.
"""

from typing import Dict, List

from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions using only the provided context. "
    "If the answer is not contained in the context, say "
    "\"I don't have enough information to answer that.\" "
    "Cite sources using their [Source N] label when relevant."
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"),
    ]
)

_ROLES = {"system": "system", "human": "user", "ai": "assistant"}


def format_context(matches: List[Dict]) -> str:
    blocks = [
        f"[Source {i}: {m['source']}, page {m['page']}]\n{m['text']}"
        for i, m in enumerate(matches, start=1)
    ]
    return "\n\n".join(blocks)


def build_messages(question: str, matches: List[Dict]) -> List[Dict]:
    """Returns chat messages in the {"role", "content"} form the Groq API expects."""
    messages = ANSWER_PROMPT.format_messages(context=format_context(matches), question=question)
    return [{"role": _ROLES[m.type], "content": m.content} for m in messages]
