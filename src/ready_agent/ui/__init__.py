"""READy's two front-ends (the Textual terminal UI and the Tkinter window) and what they share.

A front-end draws Screens and reports the user's Actions: it never touches the bus. The UI
adapters in workers/ translate between the two (workers/react/ui_view.py, workers/act/ui_input.py)."""
