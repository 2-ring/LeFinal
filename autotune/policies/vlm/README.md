# policies/vlm/ — Astra

gpt-6.2-astra controlling the arm through RUA's tools, one labelled sub-goal per action_sequence. agent.py is RUA's reference agent tools, vendored (MIT, licenses/RUA-LICENSE); controller.py is ours; prompts.py holds the instructions and sub-goal schema; tools/ holds locate.

Runs on the laptop, calls OpenAI. Interface: `AstraController(model, effort).attempt(session, goal, max_seconds)`.
