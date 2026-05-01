import pytest
import requests
from langchain_openai import ChatOpenAI
from openai.types.fine_tuning.jobs.fine_tuning_job_checkpoint import Metrics
from ragas import SingleTurnSample, EvaluationDataset, evaluate
from ragas.llms.base import LangchainLLMWrapper
from ragas.metrics import ResponseRelevancy
from ragas.metrics import FactualCorrectness

def test_response_relevance():
    llm = ChatOpenAI()
    llm_wrapper = LangchainLLMWrapper(llm)
    metrics = [ResponseRelevancy(llm=llm_wrapper), FactualCorrectness(llm=llm_wrapper)]
    responseDictionary = requests.post(
        "https://rahulshettyacademy.com/rag-llm/ask", json={
            "question": "How many articles are there in the Selenium python webdriver course?",
            "chat_history": [
            ]
        }).json()
    sample = SingleTurnSample(
        user_input="How many articles are there in the Selenium python webdriver course?",
        response= responseDictionary["answer"],
        reference="63",
        retrieved_contexts=[doc["page_content"] for doc in responseDictionary.get("retrieved_docs")],
    )
    eval_dataset = EvaluationDataset([sample])
    results = evaluate(dataset=eval_dataset,metrics = metrics)
    results.to_pandas()
    print(results)


