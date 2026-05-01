import pytest
import requests
from langchain_openai import ChatOpenAI
from ragas import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness

@pytest.mark.asyncio
async def test_verify_faithfulness():
    llm = ChatOpenAI()
    langchain_llm = LangchainLLMWrapper(llm)
    faithfulness = Faithfulness(llm=langchain_llm)
    responseDictionary = requests.post(
        "https://rahulshettyacademy.com/rag-llm/ask", json={
            "question": "How many articles and downloadable resources are there in the Selenium webdriver course?",
            "chat_history": [
            ]
        }).json()
    sample = SingleTurnSample(
        user_input="How many articles are there in the Selenium webdriver python course?",
        response=responseDictionary["answer"],
        retrieved_contexts=[doc["page_content"] for doc in responseDictionary.get("retrieved_docs")],
    )

    score = await faithfulness.single_turn_ascore(sample=sample)
    print(score)
    assert score > 0.5

