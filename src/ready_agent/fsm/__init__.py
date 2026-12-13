"""The READy state machine (v2): one module per state, plus replies.py.

IDLE -> INGESTING -> READING -> LISTENING_Q -> THINKING -> ANSWERING -> CONFIRMING -> RESUMING ->
READING ..., StopRequested from any active state back to IDLE, QuitRequested from any state to
Final. See project3/state_machine.md for the diagram."""
