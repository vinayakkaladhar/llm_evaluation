from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

llm = ChatOpenAI(model="gpt-4", temperature=0)
question = input("Enter the question: ")
response = llm.invoke(question)
print(response.content)