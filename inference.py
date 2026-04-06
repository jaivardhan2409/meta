"""
Baseline inference script for the SQL Query Optimizer OpenEnv.

Uses the OpenAI API client to run a model against the environment
and produce reproducible baseline scores on all 3 tasks.

Usage:
    export OPENAI_API_KEY=sk-...
    python inference.py
"""

import os
from openai import OpenAI
from env.environment import SQLEnv
from env.models import Action


def run_task(env: SQLEnv, task_id: int) -> float:
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    obs = env.reset(task_id=task_id)

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert SQL DBA. You rewrite SQL queries "
                "to be correct, optimized, and performant."
            ),
        }
    ]

    prompt = f"""Task #{obs.task_id}
Original Query: {obs.query}
Database Schema Context: {obs.schema_context}
Hint: {obs.hint}

Please provide the optimized query. Output ONLY the raw SQL query, no markdown formatting, no explanation."""

    messages.append({"role": "user", "content": prompt.strip()})

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=messages,
            temperature=0.0,
        )
        rewritten_query = response.choices[0].message.content.strip()
        if rewritten_query.startswith("```sql"):
            rewritten_query = rewritten_query[6:]
        if rewritten_query.endswith("```"):
            rewritten_query = rewritten_query[:-3]
        rewritten_query = rewritten_query.strip()
    except Exception as e:
        print(f"Error calling OpenAI API: {e}")
        rewritten_query = obs.query

    action = Action(
        rewritten_query=rewritten_query,
        explanation="Baseline inference using LLM",
        is_done=True,
    )

    result_obs = env.step(action)
    return result_obs.reward


def run_all_tasks():
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY environment variable is required.")

    env = SQLEnv()
    scores = {}
    for task_id in [1, 2, 3]:
        print(f"Running baseline for Task {task_id}...")
        score = run_task(env, task_id)
        scores[task_id] = score
        print(f"Task {task_id} Score: {score}")

    return scores


if __name__ == "__main__":
    try:
        scores = run_all_tasks()
        print("\nBaseline Evaluation Results:")
        for t, s in scores.items():
            print(f"Task {t}: {s}/1.0")
    except Exception as e:
        print(f"Baseline Evaluation Failed: {e}")
