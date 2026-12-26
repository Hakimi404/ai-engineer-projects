"""Two LangChain steps in a row: write a quiz question, then answer it.

Uses the free tier of Google Gemini: set GOOGLE_API_KEY first.
python -m quiz_generator.quiz "Photosynthesis"
"""

import os
import sys

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

QUESTION = ChatPromptTemplate.from_template(
    "Write one quiz question for beginners about {topic}. Reply with the question only.")
ANSWER = ChatPromptTemplate.from_template(
    "Answer this quiz question about {topic}. Give the short answer first and then explain it "
    "in two or three sentences.\n\nQuestion: {question}")


def build_chain(model):
    """topic -> {topic, question, answer}. Each step adds one entry."""
    return (
        RunnablePassthrough.assign(question=QUESTION | model | StrOutputParser())
        | RunnablePassthrough.assign(answer=ANSWER | model | StrOutputParser())
    )


def main():
    if not os.environ.get("GOOGLE_API_KEY"):
        raise SystemExit("Please set GOOGLE_API_KEY first (see README).")
    from langchain_google_genai import ChatGoogleGenerativeAI

    model = ChatGoogleGenerativeAI(model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"), temperature=0.7)
    topics = sys.argv[1:] or [input("Topic: ")]
    for result in build_chain(model).batch([{"topic": topic} for topic in topics]):
        print("\n{topic}\nQ: {question}\nA: {answer}".format(**result))


if __name__ == "__main__":
    main()
