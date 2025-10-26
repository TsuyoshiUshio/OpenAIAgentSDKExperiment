import os
import asyncio
import httpx
from dotenv import load_dotenv
from agents import Agent, Runner, function_tool
from mem0 import MemoryClient

load_dotenv()

mem0 = MemoryClient(api_key=os.getenv("MEM0_API_KEY"))
USER_ID = "tsuyoshi"

@function_tool
def search_memory(query: str, user_id: str) -> str:
    """Search through pas conversation and memories"""
    try:
        memories = mem0.search(
            query=query,
            user_id=USER_ID,
            top_k=3,
            filters={"user_id": USER_ID},
        )
    except httpx.HTTPStatusError as exc:
        print("\033[31m[Mem0 search HTTP error]")
        print(f"→ status: {exc.response.status_code}")
        print(f"→ url:    {exc.request.url}")
        print(f"→ query:  {query}")
        print(f"→ body:   {exc.response.text}\033[0m")
        raise
    except Exception as exc:  # noqa: BLE001
        print("\033[31m[Mem0 search unexpected error]")
        print(f"→ query: {query}")
        print(f"→ error: {exc!r}\033[0m")
        raise
    if memories and memories.get('results'):
        return "\n".join([f"- {mem['memory']}" for mem in memories['results']])
    return "No relevant memories found."

@function_tool
def save_memory(content: str, user_id: str) -> str:
    """Save important information to memory"""
    mem0.add(
        messages=[{"role": "user", "content": content}],
        user_id=USER_ID,
    )
    return "Information saved to memory."

agent = Agent(
    name="Personal Assistant",
    instructions="""You are a helpful personal assistant with memory capabilities.
    Use the search_memory tool to recall past conversations and user preferences.
    Use the save_memory tool to store important information about the user.
    Always personalize your responses based on available memory.""",
    tools=[search_memory, save_memory],
    model="gpt-5"
)

async def chat_with_agent(user_input: str, user_id: str) -> str:
    """
        Handle user input with automatic memory integration.

    Args:
        user_input: The user's message
        user_id: Unique identifier for the user

    Returns:
        The agent's response
    """
    result = await Runner.run(agent, user_input)
    return result.final_output

async def main():
    print("=== Simple ChatBot with Agent SDK with Mem0 ===")
    print("type 'exit' to quit\n")
    
    while True:
        user_input=input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break

        answer = await chat_with_agent(user_input, user_id=USER_ID)

        print("\n\033[36m" + "="*50)  # Cyan color
        print("Bot:", answer)
        print("="*50 + "\033[0m\n")  # Reset color        

if __name__ == "__main__":
    asyncio.run(main())
