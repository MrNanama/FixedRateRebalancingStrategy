---
name: quant-shared-access
description: "How user austin was given edit access to the quant project on 2026-11-27, what is still blocked, and how to undo"
metadata:
  node_type: memory
  type: project
  originSessionId: 58c50c06-5d3b-4695-84be-be8f7e1c5b99
  modified: 2026-11-27T22:23:09.747Z
---

On 2026-11-27 the user asked that `austin` be able to edit and run the project (and said sharing the API key is fine).

- Group `quant` (azureuser, austin) has group write + setgid on `~/rdagent-project`, `~/quant-rdagent`, `/mnt/data/rdagent-store`.
- `/home/azureuser` is `710 azureuser:quant` (traverse only); `~/.claude` had access for others removed.
- Symlinks `rdagent-project` and `miniconda3` in `/home/austin`.
- Not granted: `docker` group (root-equivalent, awaiting the user's explicit yes), and the artifact signing key (the code resets it to 600).
- Previous modes and groups: `~/permissions-before-20261127.tsv.gz`.

See [[quant-holdout-status]].
