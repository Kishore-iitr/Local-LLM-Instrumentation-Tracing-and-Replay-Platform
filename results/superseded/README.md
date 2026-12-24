# First pass (2026-12-19 to 2026-12-21), superseded

All timing runs from the first pass, kept unedited. They are not used for any reported
result (only the "session-to-session variation" table in `summary.md` reads them).

Why the whole pass was redone:

- The laptop slept during `gpu_f16-bench` repetition 3 and during an
  `overhead_cpu_q4` sample in `full` mode, adding hours to those timings.
- The replays ran in a different session from the runs they were compared with, and machine
  speed had changed (CPU Q4 decode was about half as fast), so the diffs mixed
  config and machine state.

Fix: requests are now checked for system sleep and affected repetitions are redone, the
power state is recorded, and all timing runs were repeated in a single sequence.
The quality runs were kept, since accuracy does not depend on speed.
