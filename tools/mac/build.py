"""Build the quick-start ZIP from a checkout containing the pinned LCProp source."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
KIT = HERE / "LCProp-Mac"
ROOT = HERE.parents[1]
DOCS = ROOT / "docs/user"


def checked(data, expected, name):
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {name}")
    return data


def startup_display(profile):
    # Preserve the accepted Mac preview fix without maintaining a second GUI source tree.
    overlay, = profile["overlays"]
    ref = profile["sources"]["LCProp"]["commit"]
    original = (ROOT / overlay["path"]).read_bytes()
    if sha256(original).hexdigest() != overlay["before_sha256"]:
        original = subprocess.check_output(
            ["git", "show", f"{ref}:{overlay['path']}"], cwd=ROOT
        )
    checked(original, overlay["before_sha256"], overlay["path"])
    patched = original.replace(
        b"            image.image_view.set_field(field, extent=extent, vmin=0)",
        b"""            # Startup has no result-scale state: replace both placeholder limits.
            # Scale the display only, retaining absolute intensity data and units.
            values = np.asarray(field.data)
            finite = values[np.isfinite(values)]
            peak = float(np.max(finite)) if finite.size else 0.0
            image.image_view.set_field(
                field, extent=extent, vmin=0.0, vmax=peak if peak > 0.0 else 1.0
            )""", 1
    )
    return overlay["file"], checked(patched, overlay["sha256"], overlay["file"])


def build():
    profile = json.loads((KIT / "profile.json").read_text())
    files = {name: (KIT / name).read_bytes() for name in
             ("Install.command", "installer.py", "profile.json", "README.txt")}
    files["requirements.txt"] = checked(
        (DOCS / "desktop-macos-arm64-requirements.txt").read_bytes(),
        profile["requirements_sha256"], "requirements.txt"
    )
    name, data = startup_display(profile)
    files[name] = data
    output = DOCS / "LCProp-Mac.zip"
    with ZipFile(output, "w") as archive:
        for name, data in sorted(files.items()):
            info = ZipInfo(f"{KIT.name}/{name}")
            info.create_system = 3
            info.external_attr = (0o100755 if name == "Install.command" else 0o100644) << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED)
    print(sha256(output.read_bytes()).hexdigest(), output.name)


if __name__ == "__main__":
    build()
