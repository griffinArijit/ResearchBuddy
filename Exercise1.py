from importlib import metadata
import json
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings,ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
from langchain_community.vectorstores import FAISS
import pandas as pd
from pydantic import BaseModel, Field
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
api=os.getenv("GOOGLE_API_KEY2")
df=pd.read_csv(r"C:\Users\lkmuser\Documents\Technical skills\Test\academic_papers.csv")
# print(df.info())
df=df.to_dict(orient="records")
docs = []
for paper in df:
    doc=Document(page_content=json.dumps(paper),
                 metadata={"title":paper["title"],"year":str(paper['year'])}
                 )
    docs.append(doc)
# print(docs[0])
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=api
)
llm=ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",
    google_api_key=api
                           )
vectore_store= FAISS.from_documents(
    documents=docs,
    embedding=embeddings
)

class search(BaseModel):
    k: int = Field(default=5, description="Number of paper to extract")
    search_query: str = Field(description="Clean semantic search query extracted from the user's question")
query_llm = llm.with_structured_output(search)
promptTemplate = PromptTemplate.from_template(
    """Answer the user's question using only the retrived records of research paper.\nIf relevant details is not available say you dont have enough information.\nGive importance to recency as context has multiple paper and year are mentioned.\nAnswer should show all paper where recent paper should be top.\nAnswer should be concise.\nRetrived Records:{context}\nQuestion:{question}"""
)
while True:
    user_query = input("\nAsk a question about the papers(or EXIT):").strip()
    if user_query.lower() == "exit":
        break
    params:search = query_llm.invoke(f"Determine the optimal number of records (k) to retrive and search query for:{user_query}")
    # print(f"")
    retrived_documents=vectore_store.similarity_search(params.search_query,k=params.k)
    context="\n".join(json.dumps(doc.metadata) for doc in retrived_documents)
    chain = promptTemplate | llm | StrOutputParser()
    response = chain.invoke({"context":context,"question":user_query})

    print("\nAnswer:")
    print(response)