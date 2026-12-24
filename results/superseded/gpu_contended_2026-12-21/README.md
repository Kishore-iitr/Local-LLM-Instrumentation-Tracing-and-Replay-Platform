# GPU timing runs of 2026-12-21 (09:11 to 14:14 UTC), superseded

Kept unedited. Not used for any reported result.

- Other programs held 869 to 3365 MiB of the 4096 MiB GPU before the server started
  (`resources[].vram_baseline_mib`). In the earlier runs of the same benchmarks it was
  at most 1138 MiB.
- An Android emulator (BlueStacks) was started during `gpu_f16` repetition 1. In that
  repetition one request took 6936 s and another 1223 s. The machine did not sleep: the
  suspend check read 0 and the Windows event log has no standby entry in that period.
- Both replays used these runs as their source, so they were redone as well.

Fix: a GPU repetition now waits until at most `protocol.max_vram_baseline_mib` (1200 MiB)
is in use, reads it again after the server stops, and is discarded and redone if the limit
is exceeded. The limit was set from the baselines of the earlier runs, before the redo, and
looks only at memory held by other programs, never at the measured speed.

The CPU and tracing-overhead runs of the same day were kept (see Limitations in the README).
