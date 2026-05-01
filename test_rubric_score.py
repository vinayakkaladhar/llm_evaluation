import pytest
import requests
from ragas import SingleTurnSample
from ragas.metrics import RubricsScore

@pytest.mark.asyncio
async def test_rubric_score(channelling):
    my_custom_rubrics = {
        "score1_description": "Answer and ground truth are completely different",
        "score2_description": "Answer and ground truth are somewhat different",
        "score3_description": "Answer and ground truth are somewhat similar",
        "score4_description": "Answer and ground truth are similar",
        "score5_description": "Answer and ground truth are exactly the same",
    }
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
    rubrics_score = RubricsScore(rubrics=my_custom_rubrics, llm=channelling)
    score  = await rubrics_score.single_turn_ascore(sample)
    print(score)
    assert score > 6
