from langchain_openai import OpenAIEmbeddings

embed = OpenAIEmbeddings()
text = input("Enter the text: ")
embedded = embed.embed_query(text)
print(embedded)
