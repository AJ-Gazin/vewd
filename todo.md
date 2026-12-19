# Vewd — TODO

## A button that sends the selection downstream

The `output` socket already emits the grid selection as one batch (items fitted to the
first one's size) whenever another node consumes it, and the passthrough wins when an
`input` is wired. What's missing is a one-click path: a button that queues a run so the
current selection flows into the downstream branch (e.g. an upscale), without queueing
the whole workflow by hand.

Open questions:
- Queue only the branch fed by Vewd's output (`/prompt` accepts
  `partial_execution_targets`) or the whole workflow?
- Should an ordinary queue keep sending the selection, or only the button?
