from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.globals import set_debug
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories.in_memory import ChatMessageHistory
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

import numpy as np

embeddings = OpenAIEmbeddings()
llm = ChatOpenAI()
document = TextLoader("product-data.txt").load()
text_splitup = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks =text_splitup.split_documents(document)
db = Chroma.from_documents(chunks,embeddings)
retriever = db.as_retriever()

prompt_template = ChatPromptTemplate.from_messages([
    ("system", """
    you are an assistant for answering questions. use the provided context to respond. If the answer isnt clear
    acknowledge that you dont know.
    Limit your responses to three concise sentences.
    {context}
    """),
    ("human", "{input}")
])

qa_chain = create_stuff_documents_chain(llm, prompt_template)
rag_chain = create_retrieval_chain(retriever, qa_chain)

print("chat started")
question = input("your question: ")

response = rag_chain.invoke({"input": question})
print(response['answer'])