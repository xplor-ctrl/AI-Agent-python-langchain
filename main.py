
from dotenv import load_dotenv
import os
from langchain_core.messages import HumanMessage ,AIMessage
from langchain_core.messages.tool import tool_call
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain.agents import create_openai_tools_agent,AgentExecutor
from todoist_api_python.api import TodoistAPI



load_dotenv()

todoise_api_key=os.getenv("TODOIST_API_KEY")
gemini_api_key =os.getenv("GEMINI_API_KEY")

todoist = TodoistAPI(todoise_api_key)

@tool
def add_task(task):
    """add a new task to users task list.use this when user want to add something  """
    todoist.add_task(content=task)


tools=[add_task]

llm = ChatGoogleGenerativeAI(
    model='gemini-2.5-flash',
    google_api_key=gemini_api_key,
    temperature=0.3
)

system_prompt = "you are a helpfull assistant. You will help the user add tasks."

prompt = ChatPromptTemplate.from_messages([
    ("system",system_prompt),
    MessagesPlaceholder("history"),
    ("user","{input}"),
    MessagesPlaceholder("agent_scratchpad"),

])

# chain = prompt | llm | StrOutputParser()

agent=create_openai_tools_agent(llm,tools,prompt)
agent_executor = AgentExecutor(agent=agent,tools=tools,verbose=False)


# response = chain.invoke({"input":user_input})
history=[]

while True:
    user_input=input("you:")
    response = agent_executor.invoke({"input":user_input,"history":history})
    print(response['output'])
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=response['output']))


