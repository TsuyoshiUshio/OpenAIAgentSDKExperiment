import asyncio
from dotenv import load_dotenv
from agents import Agent, Runner

from limited_session import (
    LimitedOpenAIConversationsSession,
)

load_dotenv()
session = LimitedOpenAIConversationsSession(max_history_items=3)
agent = Agent(
    name="Assistant",
    instructions="Reply very concisely."
)

async def main():
    print("=== Simple ChatBot with Agent SDK Memory ===")
    print("type 'exit' to quit\n")

    while True:
        user_input=input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break

        if user_input.lower() in ["clear"]:
            session.clear_session()
            print("Chat history cleared.")
            continue
        
        result = await Runner.run(
            agent,
            user_input,
            session=session
        )
        print("Bot:", result.final_output)

        # Display session contents with color
        print("\n\033[36m" + "="*50)  # Cyan color
        print("Session Contents:")
        print("="*50)
        for idx, message in enumerate(await session.get_items(), 1):
            role = message.get('role', 'unknown')
            content = message.get('content', '')
            print(f"{idx}. [{role.upper()}]: {content}")
        print("="*50 + "\033[0m\n")  # Reset color
        

if __name__ == "__main__":
    asyncio.run(main())
