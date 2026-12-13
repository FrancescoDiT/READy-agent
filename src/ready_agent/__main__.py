"""python -m ready_agent: the ready-agent command. The guard matters: a child process spawned to
parse a document imports this module again, and must not start READy (text/isolation.py)."""

from ready_agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
