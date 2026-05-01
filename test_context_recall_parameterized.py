import os

import pytest
import anyio
import requests
from langchain_openai import ChatOpenAI
from ragas import SingleTurnSample
from ragas.llms.base import LangchainLLMWrapper
from ragas.metrics import LLMContextPrecisionWithoutReference
from ragas.metrics import LLMContextPrecisionWithReference
from ragas.metrics import LLMContextRecall

from utils import read_json


@pytest.mark.asyncio
@pytest.mark.parametrize("getdata", read_json("data.json"), indirect=True)

async def test_context_recall(channelling,getdata):
    context_recall = LLMContextRecall(llm=channelling)
    score = await context_recall.single_turn_ascore(getdata)
    print("score is:", score)
    assert score >= 0.5

@pytest.fixture
def getdata(request):
    test_data = request.param
    response_dictionary = requests.post(
        "https://rahulshettyacademy.com/rag-llm/ask", json={
            "question": test_data["question"],
            "chat_history": [
            ]
        }).json()
    sample = SingleTurnSample(
        user_input=test_data["question"],
        retrieved_contexts=[response_dictionary["retrieved_docs"][0]["page_content"],
                            response_dictionary["retrieved_docs"][1]["page_content"],
                            response_dictionary["retrieved_docs"][2]["page_content"],
                            response_dictionary["retrieved_docs"][3]["page_content"]],
        reference="23"
    )
    return sample