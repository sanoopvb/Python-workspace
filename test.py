
from dotenv import load_dotenv
from crewai.llm import LLM
from crewai import Agent, Task, Crew
load_dotenv()

llm = LLM(
    provider="openai",  # MUST be 'openai' because LM Studio mimics OpenAI API
    model="lm-studio/hugging-quants/llama-3.2-1b-instruct",  # e.g., "gpt-3.5-turbo"
    api_key="lm-studio",  # Dummy but required
    api_base="http://localhost:1234/v1/chat/completions" , # LM Studio's local server URL
    api_model="llama-2-7b-chat" 
)


# Define agent
test_agent = Agent(
    name="Tester",
    role="Answer simple questions",
    goal="Respond to queries with factual accuracy",
    backstory="A testing assistant",
    llm=llm
)

# Define a task
test_task = Task(
    description="What is the capital of France?",
    expected_output="Answer should be simple ans a brief history of the city",
    agent=test_agent
)

# Run the crew
crew = Crew(agents=[test_agent], tasks=[test_task])
result = crew.kickoff()

print("\n\nFinal Result:", result)