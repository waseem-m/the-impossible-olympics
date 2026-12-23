# Reproducibility manifest

The frozen-athlete audit and the follow-up use two separate artifact directories. Their logical collection names are **audit** (athlete-audit-v1) and **cat-pilot** (athlete-audit-cat-falls-v1). They live on the research workstation's shared project storage under artifacts/. The repository contains compact evidence and digests. The archives retain all original bytes, including failed adapter attempts, corrected replays and detailed per-start receipts.

| File | What it binds |
| --- | --- |
| [Checkpoint map](manifest/checkpoint-map.csv) | Each scored ID, policy bytes, native view and canonical recipe hash, with its registry row, screening receipt and confirmation receipt where applicable. |
| [Cat pilot map](manifest/cat-pilot-map.csv) | Each pilot case group, exact checkpoint ID, substep signals and originating confirmation receipt. |
| [Raw checksums](manifest/raw-checksums.csv) | Collection, relative path, byte count and SHA-256 for existing JSON, NPZ and compressed trial exports. It includes superseded artifacts as well as the effective receipts listed in the maps. |
| [Code revisions](manifest/code-revisions.json) | Inherited Tier 1 engine revision and selected source-file hashes, first public audit implementation, verified audit release revision and exact Cat pilot execution revision. |

The checkpoint map uses **checkout/** for tracked files and **workspace/** for sibling research archives. The file portion is relative to that root. The **recipe hash** covers the deployment recipe stored in the registration row, encoded as sorted-key JSON with compact separators. The registry file itself has a raw-byte digest in the raw-checksum table. This records the interface and configuration used to score the checkpoint. The prior ledger traces original specialist training configurations, and the [training settings excerpt](evidence/confirmed-recipes.csv) identifies the main confirmed recipes. A packed actor's metadata may lack original optimizer settings.

Original audit workers produced some receipts before the publication commits. A job-specific Git tree was not embedded in each of those historical receipts. The manifest identifies the available source milestones and preserved receipts without assigning a retroactive exact code hash to each original job. The Cat pilot records its execution commit directly in design.json. Its replay verified the original per-start position trace, reset and physical fingerprints before applying the new scoring rule.

Verify locally from extras/ in the audit checkout with the existing project Python environment. Set the two input variables to the existing artifact directories. Verification reads the archives and checks the versioned manifest. It runs no simulations.

```sh
export OLYMPICS_PYTHON="$PWD/../../.venv/bin/python"
./run -m athlete_audit.provenance "$audit_archive" "$cat_pilot_archive" \
    "$PWD/../docs/athlete-audit/manifest" --verify
```

To regenerate the Cat fall summary from preserved substep signals, write to a new path with `./run -m athlete_audit.cat_fall_report "$cat_pilot_archive" "$new_csv"`. The producer is `athlete_audit.cat_falls`. It requires a new output directory, and the pilot's original execution revision is listed in the manifest.
