from langchain.agents import create_agent
# from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import search_tavily, scrape_website
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0,api_key=os.getenv("GROQ_API_KEY"))

def build_search_agent():
    return create_agent(model=llm,tools=[search_tavily])

def build_scrape_agent():
    return create_agent(model=llm,tools=[scrape_website])

writer_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an expert research writer. Write clear, structured and insightful reports."""),
    ("human", """Write a detailed research report on the topic below.
    
    topic : {topic}
    
    Research Gathered : 
    {research}
    
    Structure the report as :
    - Introduction
    - key findings (minimum 3 well explained points)
    - Conclusion
    - Sources (list all the URLs found in the research))

    Be detailed, Factual and professional. """),
])

writer_chain = writer_prompt | llm | StrOutputParser()

critic_prompt = ChatPromptTemplate.from_messages([
("""system : You are a sharp and construcitve research critic. Be honest and specific."""),
("human", """Review the research report below and evaluate it strictly.

Report : {report}

Respond in this exact format : 

Scores : X/10 (X is the score)

Strengths :
- ...
- ...

Areas for Improvement :
- ...
- ...

One line verdict :
- ..."""),
])

critic_chain = critic_prompt | llm | StrOutputParser()