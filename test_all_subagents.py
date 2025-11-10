#!/usr/bin/env python3
"""
Test the 'all' sub-agents functionality
"""

import os
import sys
from dotenv import load_dotenv

# Add the Agents directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'Agents'))

from Agents.agent_system import build_graph, DevAgentState
from langchain_core.messages import HumanMessage

def test_all_subagents():
    """Test the 'all' sub-agents functionality"""
    
    # Load environment variables
    load_dotenv()
    
    # Build the graph
    graph = build_graph()
    
    print("🧪 Testing 'All' Sub-Agents Functionality")
    print("=" * 60)
    
    # Social media automation project
    project = """
    We are looking for an experienced freelancer who can develop 7 different AI and automation projects under one integrated system. Project details are as follows:

    Social Media Content Creation and Publishing Automation Goal: Automatically take promotional data about our products, generate content, and post it on the following platforms: Instagram, LinkedIn.
    Functions:

    Create 4 posts per day (120 texts + 120 images per month).
    Automatically generate captions and hashtags.
    Automatically upload content to platforms.
    Image Generation: DALL·E 3 or Google Imagen (Gemini) – open to alternatives.
    Text Generation: GPT-3.5, GPT-4, DeepSeek, Gemini Flash, Claude 3 Haiku, Claude 3.5 Sonnet.

    Example Combinations:
    Cheapest: Gemini
    Most stable: GPT-3.5 + DALL·E 3
    Highest quality: GPT-4 / Claude Sonnet

    Output Format: Platform-ready image + text packages.
    """
    
    print(f"Project: Social Media Content Creation and Publishing Automation")
    print("\n" + "=" * 60)
    
    # Initialize state
    state = DevAgentState(
        messages=[HumanMessage(content=project)],
        task=project
    )
    
    print("\n1️⃣ Initial analysis...")
    result = graph.invoke(state)
    print(f"Manager: {result['output']}")
    
    # User chooses research
    print("\n2️⃣ User chooses research...")
    state = DevAgentState(
        messages=result["messages"] + [HumanMessage(content="research")],
        task=project,
        awaiting_confirmation_for=result.get("awaiting_confirmation_for", ""),
        recommended_route=result.get("recommended_route", "")
    )
    
    result = graph.invoke(state)
    print(f"Manager: {result['output']}")
    
    # User chooses "all"
    print("\n3️⃣ User chooses 'all' sub-agents...")
    state = DevAgentState(
        messages=result["messages"] + [HumanMessage(content="all")],
        task=project,
        awaiting_confirmation_for=result.get("awaiting_confirmation_for", ""),
        current_researcher_subagent="all"
    )
    
    result = graph.invoke(state)
    print(f"\n🔬 Complete Analysis from All Sub-Agents:")
    print("=" * 60)
    print(result['output'])
    print("=" * 60)
    
    print(f"\n✅ Analysis complete!")
    print(f"Next agent: {result.get('next_agent')}")
    print(f"Awaiting: {result.get('awaiting_confirmation_for')}")

if __name__ == "__main__":
    test_all_subagents()
