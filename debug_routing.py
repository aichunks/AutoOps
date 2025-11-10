#!/usr/bin/env python3
"""
Debug the routing issue
"""

import os
import sys
from dotenv import load_dotenv

# Add the Agents directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'Agents'))

from Agents.agent_system import build_graph, DevAgentState
from langchain_core.messages import HumanMessage

def debug_routing():
    """Debug the routing flow step by step"""
    
    # Load environment variables
    load_dotenv()
    
    # Build the graph
    graph = build_graph()
    
    print("🐛 Debugging Routing Issue")
    print("=" * 50)
    
    # Test project
    project = "Build a social media automation system for Instagram and LinkedIn"
    
    print(f"Project: {project}")
    print("\n" + "=" * 50)
    
    # Step 1: Initial state
    state = DevAgentState(
        messages=[HumanMessage(content=project)],
        task=project
    )
    
    print("\n1️⃣ Initial analysis...")
    result = graph.invoke(state)
    print(f"Manager: {result['output']}")
    print(f"Next agent: {result.get('next_agent')}")
    print(f"Awaiting: {result.get('awaiting_confirmation_for')}")
    print(f"Recommended route: {result.get('recommended_route')}")
    
    # Step 2: User chooses research
    print("\n2️⃣ User chooses research...")
    state = DevAgentState(
        messages=result["messages"] + [HumanMessage(content="research")],
        task=project,
        awaiting_confirmation_for=result.get("awaiting_confirmation_for", ""),
        recommended_route=result.get("recommended_route", "")
    )
    
    result = graph.invoke(state)
    print(f"Manager: {result['output']}")
    print(f"Next agent: {result.get('next_agent')}")
    print(f"Awaiting: {result.get('awaiting_confirmation_for')}")
    print(f"Current sub-agent: {result.get('current_researcher_subagent')}")
    
    # Step 3: User chooses "all"
    print("\n3️⃣ User chooses 'all' sub-agents...")
    state = DevAgentState(
        messages=result["messages"] + [HumanMessage(content="all")],
        task=project,
        awaiting_confirmation_for=result.get("awaiting_confirmation_for", ""),
        current_researcher_subagent=result.get("current_researcher_subagent", "")
    )
    
    result = graph.invoke(state)
    print(f"Manager: {result['output']}")
    print(f"Next agent: {result.get('next_agent')}")
    print(f"Awaiting: {result.get('awaiting_confirmation_for')}")
    print(f"Current sub-agent: {result.get('current_researcher_subagent')}")

if __name__ == "__main__":
    debug_routing()
