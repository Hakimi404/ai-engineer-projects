from langchain_core.language_models import FakeListChatModel

from quiz_generator.quiz import build_chain


def test_chain_keeps_topic_question_and_answer():
    model = FakeListChatModel(responses=["What do plants need?", "Light. They use it to make sugar."])
    assert build_chain(model).invoke({"topic": "Plants"}) == {
        "topic": "Plants", "question": "What do plants need?", "answer": "Light. They use it to make sugar."}
