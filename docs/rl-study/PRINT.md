# The print edition

[Download the 85-page PDF](The_Impossible_Olympics_v1.1.pdf) · [Read on GitHub](README.md) · [Evidence window](versions.md)

The report body follows `06dc918` with one rounding correction on page 29. Compute the medley gain from the [paired records](https://github.com/waseem-m/the-impossible-olympics/blob/a108fe4ae27ebea5d4d42d7ccc7f1f69d414ce1b/extras/surprise/evidence/rotation/contrasts.csv) before rounding. The mean is 5.7218 m, or 5.72 m. Subtracting the displayed two-decimal means gives 5.73 m. The cover shows the first preassigned Blind Medley race, 5.20 seconds after the start. The paper version keeps the historical appendix as a marked snapshot. It does not include the separate, later continuation results. For classroom use, see pages 3, 28–34, 50–51 and 79–81. Video links require access to this repository. The text, tables and figures work offline.

## Rebuild

Use Python 3.12, ReportLab 4.4.10, Pandoc 3.1.3, FFmpeg, Fontconfig, Lato and DejaVu Sans Mono, Poppler and a XeLaTeX installation with the packages in [the print script](print_edition.py). The script uses no simulation dependencies and refuses to replace an output. Run from this directory with a new destination.

```sh
workdir=$(mktemp -d)
: "${legacy_pdf:?Set legacy_pdf to the 68-page original PDF}"
git show a108fe4:extras/surprise/films/The_Blind_Medley.mp4 > "$workdir/medley.mp4"
python3 print_edition.py --film "$workdir/medley.mp4" \
    --previous "$legacy_pdf" --output "$workdir/report.pdf"
```

Set `legacy_pdf` to the published 68-page v1.0 document. Only its two printed charts on page 21 are extracted. Alternatively replace `--previous "$legacy_pdf"` with `--charts "$chartdir"` and provide the two previously released figures `algorithms.png` and `cohorts.png` there. No original evaluation files are necessary. For layout diagnosis add `--work "$workdir/typesetting"` to retain intermediates. The other illustrations come from the Markdown graphs, the seven pinned PNG files and the film.

Check the contents links, graph labels, page breaks, tables, time of the race still and the imprint. The distributed PDF has SHA-256 `44445f760245ece5923ce8a9015ed1e03898ddaa83c848f82e5cc78fe99abc49`. Different PDF creation dates, font packages or tool versions may change the byte digest.
