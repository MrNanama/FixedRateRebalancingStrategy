---
name: quant-restore-point
description: "Local restore point of the working quant project made 2026-11-28 before big changes, and how to restore it"
metadata:
  type: reference
---

`/mnt/data/snapshots/restore-2026-11-28/restore.sh <code|env|data|image|results|all>` previews; add `--apply` to restore. Replaced files are kept in `/mnt/data/snapshots/replaced-<time>/`. Docker image pinned as `local_qlib:working-2026-11-28`. Preview matched originals and a dummy-file restore worked on 2026-11-28.

Not covered: `pickle_cache`, per-run `result.h5` and combined factor tables, OS/Docker setup, loss of the VM. Do not modify or delete the snapshot without the user's say-so.

See [[quant-github-snapshot]].
