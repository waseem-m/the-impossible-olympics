"""Optional preview using system librsvg after node tools/picture.js."""
import sys
import gi,cairo
gi.require_version("Rsvg","2.0")
from gi.repository import Rsvg
f=Rsvg.Handle.new_from_file(sys.argv[1])
w=int(sys.argv[3]) if len(sys.argv)>3 else 1500
h=round((int(sys.argv[4]) if len(sys.argv)>4 else 760)*w/(int(sys.argv[5]) if len(sys.argv)>5 else 1500))
canvas=cairo.ImageSurface(cairo.FORMAT_ARGB32,w,h)
rect=Rsvg.Rectangle()
rect.width,rect.height=w,h
f.render_document(cairo.Context(canvas),rect)
canvas.write_to_png(sys.argv[2])
