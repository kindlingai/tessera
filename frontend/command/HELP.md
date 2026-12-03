Welcome to tessera!

--help for the full set of CLI options

Quick start using the built-in model:

  tessera "start me a small qwen model"

or

  tessera "generate me an image of people around a campfire"

Linux host memory:

  tesserax compact-memory [--dry-run] [--report-only] [--headroom-mib <n>] [--force] [--json]

  Inspect free blocks with --report-only. Use --dry-run for a read-only
  preview. To compact memory, stop GPU workloads and run with sudo.
  This drops host caches and temporarily reserves hugepages. The default
  headroom is 4096 MiB. --force bypasses the active-process check.
