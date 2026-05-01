import requests
from langchain_openai import ChatOpenAI
from ragas import SingleTurnSample
from ragas.llms.base import LangchainLLMWrapper
from ragas.metrics import ResponseRelevancy


def test_response_relevance():
    llm = ChatOpenAI()
    llm_wrapper = LangchainLLMWrapper(llm)
    response_relevance = ResponseRelevancy(llm=llm_wrapper)
    responseDictionary = requests.post(
        "https://rahulshettyacademy.com/rag-llm/ask", json={
            "question": "How many articles and downloadable resources are there in the Selenium webdriver course?",
            "chat_history": [
            ]
        }).json()
    sample = SingleTurnSample(
        user_input="How many articles are there in the Selenium webdriver python course?",
        response= responseDictionary["answer"],
    )
    score = response_relevance.single_turn_ascore(sample)
    print(score)
    assert score >= 90
