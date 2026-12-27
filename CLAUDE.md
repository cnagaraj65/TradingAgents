# CLAUDE.md

Rules for working in this repository, a fork of TauricResearch/TradingAgents
(v0.2.3) with its own Streamlit app and Polygon data module.

- Research tool only. Never add code that places orders.
- Never print, copy or commit API keys. They live in `..\.env`.
- Ask me before any run that calls a paid LLM API, and estimate the number of calls.
- Tests must not use the network. Use fakes for Polygon, Yahoo and the LLM.
- Missing or failed data must be reported as missing. Never fill in or guess a value.
- Write the failing test first, then the fix. Show the test output before saying done.
- Do not edit files in `results/`. They are evidence.
- Change only what the task needs. No unrelated refactoring.
