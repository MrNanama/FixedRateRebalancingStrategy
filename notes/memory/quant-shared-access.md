---
name: quant-shared-access
description: "How austin (edit) and max (read-only) were given access to the quant project, what is still blocked, and how to undo"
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

2026-11-28: `max` given read-only access, deliberately NOT in `quant` (the group can write). Uses ACLs: `u:max:rX` plus default ACL on the three folders, `u:max:--x` on `/home/azureuser`; signing key excluded. Installed the `acl` package and removed other-write bits (181 paths, listed in `~/world-writable-before-20261128.txt`). Undo: `sudo setfacl -R -x u:max` and `-d -x u:max` on those paths.
