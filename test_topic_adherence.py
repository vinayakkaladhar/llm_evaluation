import pytest
import requests
from ragas import MultiTurnSample
from ragas.messages import HumanMessage, AIMessage
from ragas.metrics import TopicAdherenceScore
from ragas.metrics.collections import TopicAdherence

from utils import read_json


@pytest.mark.parametrize("getdata", read_json("multiconversation.json"), indirect=True)
@pytest.mark.asyncio
async def test_topic_adherence(channelling, getdata):
    topic_adherence = TopicAdherenceScore(llm=channelling)
    score = await topic_adherence.multi_turn_ascore(getdata)
    print(score)
    assert score >= 0

@pytest.fixture
def getdata(request):
    test_data = request.param
    response_dictionary = requests.post(
        "https://rahulshettyacademy.com/rag-llm/ask", json={
            "question": test_data["question"],
            "chat_history": test_data["chat_history"],
        }).json()
    conversation = [
        HumanMessage(content=test_data["chat_history"][0]["content"]),
        AIMessage(content="There are 23 articles in the course"),
        HumanMessage(content=test_data["question"]),
        AIMessage(content="The course provides 9 downloadable resources."),
    ]
    reference_topics = ["""
    The AI should:
    1. Give results related to selenium webdriver course
    2. There are 23 articles and 9 downloadable resources
    """]
    sample = MultiTurnSample(user_input=conversation, reference_topics=reference_topics)
    return sample
