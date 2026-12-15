"""Embed the supplied OFL typefaces for browsers that isolate local font files."""
from pathlib import Path
from base64 import b64encode

HERE = Path(__file__).resolve().parent
SOURCES = (("Regular",400), ("Bold",700), ("Heavy",800), ("Black",900), ("BlackItalic",900))


def render():
    rows = ["/* Lato, OFL license and attribution in ../stadium/fonts/OFL.txt */"]
    for face,weight in SOURCES:
        path = HERE.parent / "stadium" / "fonts" / f"Lato-{face}.ttf"
        payload = b64encode(path.read_bytes()).decode("ascii")
        style = "italic" if face.endswith("Italic") else "normal"
        rows.append("@font-face{font-family:Lane;src:url(data:font/ttf;base64,"+
                    payload+") format('truetype');font-weight:"+str(weight)+
                    ";font-display:swap;font-style:"+style+"}")
    (HERE / "fonts.css").write_text("\n".join(rows)+"\n")


if __name__ == "__main__":
    render()
