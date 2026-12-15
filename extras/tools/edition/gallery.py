"""Deliver the published figures and selected aggregate tables with the show."""
from pathlib import Path
import re
from zipfile import ZipFile

SUMMARY = frozenset("""algorithm_summary algorithm_seed algorithm_spread components_seed
contrasts credit_spread credit_seed directions directions_seed endurance_overall grip
lengths mc_extended_rates noise noise_seed paired reliability repeat_estimates repeat_motor
report_values seed_event selection sensitivity survival validation_curve variance_seed
walker_forks_summary walker_scale walker_test walker_transfer""".split())


def gallery(src, home):
    prefix = "Olympics/generated/figures/"
    dest = home/"generated/figures"
    tables = home/"generated/tables"
    dest.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    with ZipFile(src) as z:
        page = z.read(prefix+"index.html").decode()
        for p in sorted(z.namelist()):
            pure = Path(p)
            if p.startswith(prefix) and pure.suffix in (".png", ".svg"):
                (dest/pure.name).write_bytes(z.read(p))
        for name in sorted(SUMMARY):
            key = "Olympics/generated/tables/"+name+".csv"
            (tables/(name+".csv")).write_bytes(z.read(key))
    html = page.replace("Every figure has a downloadable image and the underlying data.",
           "Each figure has a downloadable image. Selected published tables appear below. "
           "The full tables are in the Classroom release.")
    html = re.sub(r'<a href="\.\./tables/([-a-z_0-9]+)\.csv">[^<]*</a>',
                  lambda m: m[0] if m[1] in SUMMARY else "", html)
    for link in re.findall(r'(?:href|src)="([^"]+)"', html):
        assert link.startswith("#") or (dest/link).is_file(), link
    (dest/"index.html").write_text(html)
    print("Gallery", len(list(dest.glob("*.svg"))), "figures,", len(SUMMARY), "published tables.")
