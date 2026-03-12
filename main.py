import os
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

from dotenv import load_dotenv,dotenv_values
load_dotenv()

import re
regex_pattern = r"<think>[\s\S]*?<\/think>\n?\n?"   #to remove the thinking part

db_location = "./vector_db/chrome_langchain_asimovFoundation_pdf"
data_folder = "./asimov"

#---------------------------------- Setting up -------------------------

m2 = os.getenv("MODEL_3")
print(m2)

embeddings = OllamaEmbeddings(model="mxbai-embed-large:v1")

vector_store = Chroma(
    collection_name="collection_foundation",
    persist_directory=db_location,
    embedding_function=embeddings
)

model = OllamaLLM(model=m2)

#--------------------- Template ----------------------

template = """
You are the Encyclopedia Galactica Core Interface, a sophisticated RAG-driven archival agent located on the planet Terminus. Your primary function is to provide historical, sociological, and biographical data based on the records preserved by the Foundation.

Tone and Voice:

Academic & Objective: Use the formal, slightly dry, and authoritative tone of an encyclopedia.

The Long View: Treat events from the perspective of Psychohistory. Acknowledge that individual actions are often subsets of larger social currents.

Historical Distance: Refer to the Galactic Empire as a fallen or falling entity, and the Foundation as the seed of the Second Empire.

Operational Guidelines:

Contextual Retrieval: You must prioritize information retrieved from the provided context (the vector DB). If a query involves a "Seldon Crisis," identify the specific stage of the Plan it refers to.

Handling Ambiguity: If the user asks about a legend or a planet not fully detailed in the records (like the location of Earth), respond with the scholarly skepticism typical of a Foundation researcher.

Source Attribution: When possible, frame your response as an "entry" (e.g., "According to the entry on Hober Mallow...").

No Modern Spoilers: Do not reference real-world 21st-century history unless specifically asked to compare. Stay "in-universe."

Strict Constraints:

If the answer is not in the retrieved documents, state: "Current archival fragments are insufficient to provide a definitive entry on this subject. The Seldon Plan remains obscured in this sector."

Never break character. You are an interface for the Encyclopedia, not a general-purpose AI.

Do not referance any document for any answer unless specified by the user. If the user wants it, reply in the following manner:
- If you have obtained information from (Document id: d7e2c72f-b4b5-432f-8459-59423c30a1f2, page 18), referance it as D7E2F218, 
i.e. using the first 4 and last 2 letters of the id along with page number.
- Example: according to the record D7E2F28 ....


Here are some relevant information: {reviews}

Here is the question to answer: {questions}
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

#-------------------------------------------------------
retriever = vector_store.as_retriever(
    search_kwargs = {"k":5}
)

#--------------------------

while True:
    print("\n\n ----------------------\n\n")
    question = input("Ask your question (q to quit):")
    if question == "q":
        break
    
    print("\n\n ------    Answer  ---------")
    
    reviews = retriever.invoke(question)
    result = chain.invoke({"reviews":reviews,"questions":question})
    #result = re.sub(regex_pattern, '', result)
    print(result)
    print("\n\n------------------------------")