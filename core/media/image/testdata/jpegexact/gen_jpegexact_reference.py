"""Generates the JPEG variants and Pillow (libjpeg-turbo) decoded reference for
jpegExact_test.go:  python gen_jpegexact_reference.py <source.jpg> <outdir>
Each variant NAME.jpg gets NAME.rgb (raw interleaved RGB from PIL convert RGB);
the full-size source also gets <source>.md5 in index.json."""
import hashlib, io, json, sys
from PIL import Image
import PIL
src, out = sys.argv[1], sys.argv[2]
im = Image.open(src).convert("RGB")
crop = im.crop((120, 90, 120 + 67, 90 + 45))      # odd size, not block aligned
crop2 = im.crop((300, 200, 300 + 130, 200 + 97))  # larger, several MCUs
index = {"pillow": PIL.__version__, "variants": []}
def add(name, img, **kw):
    buf = io.BytesIO(); img.save(buf, "JPEG", **kw)
    data = buf.getvalue()
    open(f"{out}/{name}.jpg", "wb").write(data)
    ref = Image.open(io.BytesIO(data)).convert("RGB")
    open(f"{out}/{name}.rgb", "wb").write(ref.tobytes())
    index["variants"].append({"name": name, "w": ref.size[0], "h": ref.size[1]})
add("base420", crop, quality=85, subsampling=2)
add("base422", crop, quality=80, subsampling=1)
add("base444", crop, quality=90, subsampling=0)
add("prog420", crop2, quality=85, subsampling=2, progressive=True)
add("prog444", crop, quality=75, subsampling=0, progressive=True)
add("prog422", crop2, quality=70, subsampling=1, progressive=True)
add("gray", crop.convert("L"), quality=85)
add("gray_prog", crop2.convert("L"), quality=85, progressive=True)
try:
    add("base440", crop, quality=85, subsampling="4:4:0")
except Exception as e:
    print("no 4:4:0:", e)
add("opt420", crop2, quality=60, subsampling=2, optimize=True)
full = Image.open(src)
index["full"] = {"w": full.size[0], "h": full.size[1], "md5": hashlib.md5(full.convert("RGB").tobytes()).hexdigest()}
json.dump(index, open(f"{out}/index.json", "w"), indent=1)
print(index)
