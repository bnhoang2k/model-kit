import ast
import json
import os
import re
import runpy
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from model_kit._shipped import PRIVATE_BAR_FILE


def test_core_never_imports_bpy():
    code = ("import sys, pkgutil, importlib, model_kit.core\n"
            "for m in pkgutil.walk_packages(model_kit.core.__path__, 'model_kit.core.'): importlib.import_module(m.name)\n"
            "print(sorted(k for k in sys.modules if k.split('.')[0] in {'bpy','mathutils','bmesh','scipy','trimesh'}))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": "src"}, check=True)
    assert out.stdout.strip() == "[]"


# The names and the wording this repository must never ship sit in a private list, held back from the
# public release; the scanner's own tests use made-up ones.
PRIVATE_NAMES = Path(__file__).resolve().parent / "private" / "banned_names.py"
PRIVATE = runpy.run_path(str(PRIVATE_NAMES)) if PRIVATE_NAMES.exists() else {}
MADE_UP = ["MadeRig", "Made_", "madeup", "made-tool", "/made/", "Fake_Guitar", "Fake_Drum"]
MADE_UP_WORDING = [r"\bscroll \d+"]
# Split, so this file, which the scan reads too, holds no address whole.
MADE_UP_EMAIL = "some.one" + "@example.com"
EMAIL = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"


def _npz_text(path: Path) -> str:
    """Every name and string a .npz holds: its array names, and every string array (part names,
    rig key names, and a skeleton's JSON `info`). Number arrays hold no names and are skipped by
    their dtype, and an object array (which would need pickle) raises."""
    out = []
    with np.load(path, allow_pickle=False) as z:
        for key in z.files:
            out.append(key)
            array = z[key]
            if array.dtype.kind in "US":
                out += [str(v) for v in array.ravel().tolist()]
    return "\n".join(out)


def _glb_text(path: Path) -> str:
    from model_kit.core.glb import read_glb_json

    return json.dumps(read_glb_json(path), ensure_ascii=False)


def _png_text(path: Path) -> str:
    """The text and EXIF chunks of a .png."""
    data, at, out = path.read_bytes(), 8, []
    while at < len(data):
        size, kind = struct.unpack_from(">I4s", data, at)
        body = data[at + 8:at + 8 + size]
        if kind == b"zTXt":
            key, _, packed = body.partition(b"\0")
            body = key + b" " + zlib.decompress(packed[1:])
        elif kind == b"iTXt":
            key, _, rest = body.partition(b"\0")
            language, translated, text = rest[2:].split(b"\0", 2)
            body = b" ".join([key, language, translated, zlib.decompress(text) if rest[0] else text])
        if kind in (b"tEXt", b"zTXt", b"iTXt", b"eXIf"):
            out.append(body.decode("utf-8", "replace"))
        at += 12 + size
    return "\n".join(out)


def _webp_text(path: Path) -> str:
    """The EXIF and XMP chunks of a .webp."""
    data, at, out = path.read_bytes(), 12, []
    while at < len(data):
        kind, size = struct.unpack_from("<4sI", data, at)
        if kind in (b"EXIF", b"XMP "):
            out.append(data[at + 8:at + 8 + size].decode("utf-8", "replace"))
        at += 8 + size + size % 2
    return "\n".join(out)


def _exr_text(path: Path) -> str:
    """The name of every attribute in an .exr's header, and the value of every string one."""
    data, at, out = path.read_bytes(), 8, []
    while data[at]:
        name, kind, rest = data[at:].split(b"\0", 2)
        at = len(data) - len(rest)
        (size,) = struct.unpack_from("<i", data, at)
        out.append(name.decode())
        if kind == b"string":
            out.append(data[at + 4:at + 4 + size].decode("utf-8", "replace"))
        at += 4 + size
    return "\n".join(out)


# Compressed bytes spell a name or an email address by chance, so a binary file is never read as
# text: each kind has a reader of the text it really holds.
BINARY_TEXT = {".npz": _npz_text, ".glb": _glb_text, ".png": _png_text, ".webp": _webp_text,
               ".exr": _exr_text}


def scan(files: list[Path], names: list[str], wording: list[str] = ()) -> list[tuple[str, str]]:
    """(file, what it holds) for every banned name, banned wording and email address in `files`. A
    file of a kind not in `BINARY_TEXT` is read as UTF-8, so a new binary kind raises here."""
    patterns = [re.compile(EMAIL), *(re.compile(w, re.IGNORECASE) for w in wording)]
    hits = []
    for path in files:
        text = BINARY_TEXT.get(path.suffix, Path.read_text)(path)
        hits += [(str(path), name) for name in names if name in text]
        hits += [(str(path), m[0]) for p in patterns for m in p.finditer(text)]
    return hits


def committed_files() -> list[Path]:
    """Every file of the published folders that git holds, or would take at the next `git add`."""
    allow = json.loads(Path("publish.json").read_text())["allow"]
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
                          *allow], capture_output=True, text=True, check=True).stdout
    return [p for p in map(Path, sorted(set(out.split("\0")) - {""})) if p.is_file()]


@pytest.mark.held("test/private/banned_names.py", "publish.json")
def test_no_private_names_or_wording():
    files = committed_files()
    assert {"REFERENCE.md", "CHANGELOG.md", "README.md"} <= {str(p) for p in files}
    assert {".js", ".html", ".json", ".txt", ".glb", ".npz"} <= {p.suffix for p in files}
    assert scan(files, PRIVATE["BANNED"], PRIVATE["WORDING"]) == []


def unmarked_reads(tree: ast.Module, unpublished: set[str]) -> list[str]:
    """The tests in `tree` that open a path with a part named in `unpublished` and have no `held` mark.
    A test opens what it names itself, and what the module's own helpers, fixtures and constants name."""
    def is_path(node: ast.AST) -> bool:
        return isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)

    def opens(node: ast.AST, seen: frozenset[str]) -> bool:
        body = node.body if isinstance(node, ast.FunctionDef) else [node.value]
        used = {a.arg for a in ast.walk(node) if isinstance(a, ast.arg)}
        for inner in (i for part in body for i in ast.walk(part)):
            joined = [inner.left, inner.right] if is_path(inner) else []
            texts = [i.value for i in [*joined, inner] if isinstance(i, ast.Constant) and isinstance(i.value, str)]
            if any((joined or "/" in text) and unpublished & set(text.split("/")) for text in texts):
                return True
            if isinstance(inner, ast.Name):
                used.add(inner.id)
        return any(opens(top[name], seen | {name}) for name in used & set(top) - seen)

    top = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    top |= {t.id: n for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    return [name for name, node in top.items() if name.startswith("test_") and opens(node, frozenset({name}))
            and not any("mark.held(" in ast.unparse(d) for d in node.decorator_list)]


@pytest.mark.held("publish.json")
def test_a_test_that_opens_an_unpublished_file_is_marked():
    """The public copy leaves out the files of `keep`, so such a test would fail there."""
    keep = [k.removesuffix("/**") for k in json.loads(Path("publish.json").read_text())["keep"]]
    unpublished = {Path(k).name for k in keep}
    assert {"01-strat", "char-07.png", "strat_before_neck_plate"} <= unpublished
    shipped = [p for p in sorted(Path("test").rglob("test_*.py"))
               if not {str(p), *map(str, p.parents)} & set(keep)]
    found = {str(p): names for p in shipped if (names := unmarked_reads(ast.parse(p.read_text()), unpublished))}
    assert found == {}, 'mark each with @pytest.mark.held("<path>")'


@pytest.mark.parametrize("source, faults", [
    ("def test_a():\n    load(BARS / 'gone' / 'scene')", ["test_a"]),
    ("def test_a():\n    load('bars/gone/scene')", ["test_a"]),
    ("HERE = BARS / 'gone'\ndef test_a():\n    load(HERE)", ["test_a"]),
    ("def scene():\n    return load(BARS / 'gone')\ndef test_a(scene):\n    scene.check()", ["test_a"]),
    ("def scene():\n    return load(BARS / 'gone')\ndef test_a():\n    scene().check()", ["test_a"]),
    ("@pytest.mark.held('bars/gone')\ndef test_a():\n    load(BARS / 'gone')", []),
    ("NAMES = {'gone', 'here'}\ndef test_a(bar):\n    assert bar.name not in NAMES", []),
    ("def test_a():\n    load(BARS / 'here')", []),
])
def test_an_unmarked_read_is_found(source, faults):
    assert unmarked_reads(ast.parse(source), {"gone"}) == faults


def test_no_private_bar_file():
    assert sorted(Path("bars").rglob(PRIVATE_BAR_FILE)) == []


def test_text_is_scanned_for_names_wording_and_email(tmp_path):
    for name in ("a.md", "a.js", "a.html", "a.allow", "LICENSE"):
        path = tmp_path / name
        path.write_text(f"see {MADE_UP[3]}, Scroll 12, {MADE_UP_EMAIL}")
        assert scan([path], MADE_UP, MADE_UP_WORDING) == [
            (str(path), MADE_UP[3]), (str(path), MADE_UP_EMAIL), (str(path), "Scroll 12")]
        path.write_text("see the scroll")
        assert scan([path], MADE_UP, MADE_UP_WORDING) == []


def test_glb_names_scanned(tmp_path):
    glb = tmp_path / "a.glb"
    body = json.dumps({"asset": {"version": "2.0"}, "meshes": [{"name": MADE_UP[5] + "_01"}]}).encode()
    body += b" " * (-len(body) % 4)
    chunk = struct.pack("<I4s", len(body), b"JSON") + body
    glb.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(chunk)) + chunk)
    assert scan([glb], MADE_UP) == [(str(glb), MADE_UP[5])]


def test_npz_strings_scanned(tmp_path):
    npz = tmp_path / "a.skeleton.npz"
    info = json.dumps({"piece": MADE_UP[5] + "_01", "seed": 1})
    np.savez(npz, limb_id=np.array(["trunk", "branch.1"]), pts=np.zeros((2, 3)),
             info=np.asarray(info))
    assert scan([npz], MADE_UP) == [(str(npz), MADE_UP[5])]
    np.savez(npz, limb_id=np.array(["trunk", MADE_UP[1] + "x"]))
    assert scan([npz], MADE_UP) == [(str(npz), MADE_UP[1])]
    np.savez(npz, **{MADE_UP[3]: np.zeros(1)})  # an array name counts
    assert scan([npz], MADE_UP) == [(str(npz), MADE_UP[3])]
    np.savez(npz, pts=np.zeros((2, 3)), info=np.asarray('{"seed": 1}'))
    assert scan([npz], MADE_UP) == []


def _exr(path: Path, comment: bytes, pixels: bytes) -> None:
    path.write_bytes(b"\x76\x2f\x31\x01\x02\0\0\0" + b"compression\0compression\0"
                     + struct.pack("<i", 1) + b"\x03" + b"comment\0string\0"
                     + struct.pack("<i", len(comment)) + comment + b"\0" + pixels)


def test_picture_metadata_is_scanned(tmp_path):
    image = Image.new("RGB", (4, 4))
    for compressed in (False, True):
        for add in ("add_text", "add_itxt"):
            info = PngImagePlugin.PngInfo()
            getattr(info, add)("File", MADE_UP[4] + "x.blend", zip=compressed)
            image.save(tmp_path / "a.png", pnginfo=info)
            assert scan([tmp_path / "a.png"], MADE_UP) == [(str(tmp_path / "a.png"), MADE_UP[4])]
    image.save(tmp_path / "a.webp", xmp=f"<x>{MADE_UP[4]}</x>".encode())
    assert scan([tmp_path / "a.webp"], MADE_UP) == [(str(tmp_path / "a.webp"), MADE_UP[4])]
    _exr(tmp_path / "a.exr", MADE_UP[4].encode(), b"")
    assert scan([tmp_path / "a.exr"], MADE_UP) == [(str(tmp_path / "a.exr"), MADE_UP[4])]


def test_pixels_that_spell_an_email_pass(tmp_path):
    """Compressed pixels are not text: bytes that look like an address there are chance."""
    chance = b"\x9ax" + b"@K.gB\x00"
    assert re.search(EMAIL, chance.decode("latin-1"))
    _exr(tmp_path / "a.exr", b"", chance)
    riff = b"WEBP" + b"VP8 " + struct.pack("<I", len(chance)) + chance
    (tmp_path / "a.webp").write_bytes(b"RIFF" + struct.pack("<I", len(riff)) + riff)
    (tmp_path / "a.png").write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I4s", len(chance), b"IDAT")
                                     + chance + bytes(4))
    assert scan([tmp_path / f"a.{kind}" for kind in ("exr", "webp", "png")], []) == []


def test_an_unknown_binary_kind_raises(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"\xff\xfe\x00\x81")
    with pytest.raises(UnicodeDecodeError):
        scan([tmp_path / "a.bin"], [])
