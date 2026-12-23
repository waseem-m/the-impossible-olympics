# The print edition

[Read version 1.2](The_Impossible_Olympics_v1.2.pdf) · [Read on GitHub](README.md) · [Evidence register](versions.md) · [Version 1.1](The_Impossible_Olympics_v1.1.pdf)

**For rehearsal.** Start at page 3. Turn to pages 38–40 for running under changing laws, 41–44 for variable hurdles, and 45–47 for the takeaway and limitations. Pages 31–37 distinguish the common exam and the recovery controls. Pages 54–57 preserve the earlier snapshots. Read the population label before comparing two counts.

The cover pairs the Cat medley at 9.40 s with the Biped hurdle field at 7.46 s in the released films. Both use the first designated exhibition key. The report works offline. External links to project evidence require repository access. The register fixes the original analysis revisions. New local evidence links in the PDF use the revision recorded in [the renderer](print_edition.py).

## Rebuild without training

Use Python 3.12, ReportLab 4.4.10, Pandoc 3.1.3, FFmpeg, Fontconfig, Lato and DejaVu Sans Mono, Poppler and XeLaTeX with the packages listed in the renderer. From this directory in the checkout run

```sh
out=$(mktemp -d)
python3 check_standard.py
python3 ../tier1/check_text.py
python3 print_edition.py --charts figures --output "$out/report.pdf" --work "$out/typesetting"
pdfinfo "$out/report.pdf"
```

The two legacy plots in figures, algorithms.png and cohorts.png, were extracted from page 21 of the 68-page v1.0 PDF. To verify that path, substitute `--previous "$legacy_pdf"` for `--charts figures` in another new directory. The other charts are local. The build checks the two film hashes and uses separate temporary files. It refuses to replace outputs. A different TeX engine or font package can affect pagination. Compare the content, links, text bounding boxes and page proofs before distributing.

The released 98-page PDF has SHA-256 `0422cf50e74cd41a3d1201e983985243cee1df9136d5a9ac8b4d9cfc0d84a41c`. Version 1.1 stays available with its original 85 pages. Its SHA-256 is `44445f760245ece5923ce8a9015ed1e03898ddaa83c848f82e5cc78fe99abc49`. The v1.1 medley gain is 5.72 m computed from unrounded paired data. Subtracting rounded scores would yield 5.73 m.
