import sys
from pathlib import Path

import pytest
from agentlys import Agentlys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Run the server with the same locked MCP version as the client.
server_params = StdioServerParameters(
    command=sys.executable,
    args=[str(Path(__file__).with_name("server.py"))],
)


async def handle_server(provider):
    """Example using a single MCP server"""
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            # Initialize the connection
            await session.initialize()

            agent = Agentlys(provider=provider)
            await agent.add_mcp_server(session)
            # Use the async version of ask
            async for message in agent.run_conversation_async(
                "Use calculator to add 1 and 2"
            ):
                print(message.to_terminal())

            async for message in agent.run_conversation_async(
                "List files and then get file1"
            ):
                print(message.to_terminal())


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_mcp_anthropic():
    await handle_server(provider="anthropic")


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_mcp_openai():
    await handle_server(provider="openai")


if __name__ == "__main__":
    import argparse
    import asyncio

    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", type=str, default="openai")
    args = parser.parse_args()
    asyncio.run(handle_server(provider=args.provider))
