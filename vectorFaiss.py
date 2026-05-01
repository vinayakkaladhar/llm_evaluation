from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.globals import set_debug
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories.in_memory import ChatMessageHistory
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

import numpy as np

llm = OpenAIEmbeddings()
document = TextLoader("job_listings.txt").load()
text_splitup = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=10)
chunks =text_splitup.split_documents(document)
db = FAISS.from_documents(chunks,llm)
retriever = db.as_retriever()
text= input("Enter the text1: ")
embedding_vector = llm.embed_query(text)
# docs = db.similarity_search_by_vector(embedding_vector)
response = retriever.invoke(text)
print(response)
