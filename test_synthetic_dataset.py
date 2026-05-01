from langchain_community.document_loaders import DirectoryLoader, UnstructuredWordDocumentLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms.base import LangchainLLMWrapper
from ragas.testset import TestsetGenerator


def test_data_creation():
    llm= ChatOpenAI(model="gpt-4", temperature=0)
    langchain_wrapper = LangchainLLMWrapper(llm)
    loader = DirectoryLoader(path="/Users/vkaladhar/Downloads/LLM Evaluation_Resources/fs11", glob="**/*.docx",
                    loader_cls=UnstructuredWordDocumentLoader)
    docs = loader.load()
    embed = OpenAIEmbeddings()
    generate_embeddings = LangchainEmbeddingsWrapper(embed)
    test_generator = TestsetGenerator(llm=langchain_wrapper, embedding_model=generate_embeddings)
    data_set = test_generator.generate_with_langchain_docs(docs, testset_size=2)
    print(data_set.to_list())
    data_set.upload()