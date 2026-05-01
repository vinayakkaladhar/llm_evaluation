import pytest
import anyio
import requests
from langchain_openai import ChatOpenAI
from ragas import SingleTurnSample
from ragas.llms.base import LangchainLLMWrapper
from ragas.metrics import LLMContextPrecisionWithoutReference
from ragas.metrics import LLMContextPrecisionWithReference
@pytest.mark.asyncio
async def test_context_precision():
    llm = ChatOpenAI(model="gpt-4", temperature=0)
    langchain_llm = LangchainLLMWrapper(llm)
    context_precision = LLMContextPrecisionWithoutReference(llm=langchain_llm)
    responseDictionary = requests.post(
        "https://rahulshettyacademy.com/rag-llm/ask", json={
        "question": "How many articles are there in the Selenium webdriver python course?",
        "chat_history": [
        ]
    }).json()
    sample = SingleTurnSample(
        user_input="How many articles are there in the Selenium webdriver python course?",
        response= responseDictionary["answer"],
        retrieved_contexts=[responseDictionary["retrieved_docs"][0]["page_content"],responseDictionary["retrieved_docs"][1]["page_content"],
                            responseDictionary["retrieved_docs"][2]["page_content"],responseDictionary["retrieved_docs"][3]["page_content"]]
    )
    score = await context_precision.single_turn_ascore(sample)
    print("score is:" , score)