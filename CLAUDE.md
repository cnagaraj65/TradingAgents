# CLAUDE.md

Rules for working in this repository, a fork of TauricResearch/TradingAgents
at v0.7.1 (branch `stockai/v0.7.1`). The v0.2.3 fork with the Streamlit app and
Polygon data module is in `..\TradingAgents`.

- Research tool only. Never add code that places orders.
- Never print, copy or commit API keys. They live in `..\.env`.
- Ask me before any run that calls a paid LLM API, and estimate the number of calls.
- Tests must not use the network. Use fakes for Polygon, Yahoo and the LLM.
- Missing or failed data must be reported as missing. Never fill in or guess a value.
- Write the failing test first, then the fix. Show the test output before saying done.
- Do not edit files in `results/`. They are evidence.
- Change only what the task needs. No unrelated refactoring.
- Follow the existing package layout and VendorError types (`tradingagents/dataflows/errors.py`).

## Environment

- Python 3.12, conda env `tradingagents`:
  `%USERPROFILE%\.conda\envs\tradingagents\python.exe`. Never install into `learnai`.
- In PowerShell, write `$env:USERPROFILE` for `%USERPROFILE%`.
- Run settings are in `stockai_config.py`.
- Test command, from this folder:
  `%USERPROFILE%\.conda\envs\tradingagents\python.exe -m pytest --basetemp=C:\Users\Public\tradingagents-pytest`
- Keep `--basetemp` there. By default pytest works under the home folder, and
  `test_ensure_api_key_prompts_and_writes_to_env` then fails and writes a fake
  `DEEPSEEK_API_KEY` into `%USERPROFILE%\.env`. Use a folder with no `.env` in it or above it.
