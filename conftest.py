import pytest
from langchain_openai import ChatOpenAI
from ragas.llms.base import LangchainLLMWrapper


@pytest.fixture
def channelling():
    llm = ChatOpenAI(model="gpt-4", temperature=0)
    langchain_llm = LangchainLLMWrapper(llm)
    return langchain_llm