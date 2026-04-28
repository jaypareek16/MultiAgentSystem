from agents import build_search_agent, build_scrape_agent, writer_chain, critic_chain



def run_research_pipeline(topic: str) -> dict:
    state = {}

    print("\n"+ "="*50 )
    print(f"Starting research pipeline for topic: {topic}")
    print("="*50 + "\n")

    search_agent = build_search_agent()
    search_result = search_agent.invoke({"messages": [("user", f"find recent, reliable and detailed information about {topic}")]})
    state["search_results"] = search_result["messages"][-1].content

    print("\n Search Result" , state["search_results"])

    reader_agent = build_scrape_agent()
    reader_result = reader_agent.invoke({"messages": [("user", f"Based on the following search results about {topic}, pick the most relevant URL and scrape it for deeper content. \n\n Search Results : {state['search_results'][:800]}")]})
    state["scraped_content"] = reader_result["messages"][-1].content

    print("\n Scraped Content" , state["scraped_content"])

    research_combined_content = {
    "topic": {topic},
    "research": {state['scraped_content']}
    }

    state['report'] = writer_chain.invoke({
        "topic": topic,
        "research" : research_combined_content
    })

    print("\n Report" , state['report'])

    print("\n"+ "="*50 )
    print("Critic Feedback on the Report")
    print("="*50 + "\n")
    state['critic_result'] = critic_chain.invoke({"report": state['report']})
    print("\n Critic Result" , state['critic_result'])

    return state


if __name__ == "__main__":
    topic = input("Enter Research Topic : ")
    state = {}
    state = run_research_pipeline(topic)
    
    