# Worker terminal send barrier

2026-11-06 UTC, owner `/root`. Base Demo `2e4f43a0`.

The independently deployed Raw session `sess_36bca8f61dd8` on task `1490673`
reported `Cannot call "send" once a close message has been sent` at 11:46:10 UTC.
The input pump completed `session.close` and closed the WebSocket while the
output pump returned from an already pending backend pull. Both pumps called
the same send function without a terminal barrier.

The fix serializes the two senders and marks a successfully sent
`session.closed` as terminal. A pending response or duplicate terminal cannot
be sent after it. Business frames before the terminal are unchanged; backend
transport cleanup and Worker slot release retain their existing behavior.

Focused regression controls the scheduling: socket close releases a pending
pull and yields to it before the supervisor can cancel it. It covers both a
late audio delta and a duplicate backend terminal.

- The two new cases fail against the frozen original Worker with the same
  send-after-close error; `terminal-race-before-junit.xml` is expected-failure
  evidence.
- With the fix, all 30 unified Worker tests pass, including both new cases,
  initialization, admission, URL modality, privacy and trace cleanup.
  See `terminal-race-worker-junit.xml`.
- Used existing project venv, no GPU, service or formal branch modified.
- New image and browser acceptance remains the deployment owner's follow-up.
