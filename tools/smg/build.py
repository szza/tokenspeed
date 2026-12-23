# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Build the pinned TokenSpeed SMG wheel with Qwen3 closer recovery."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.request
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
PIN = "1.17.1.post20261217"
VERSION = f"{PIN}+qwen3.1"
SDIST = f"tokenspeed_smg-{PIN}"
SOURCE_URL = (
    "https://files.pythonhosted.org/packages/24/fe/"
    f"e93689f413f8db02d5cb4320233f866656ff73051c0903c70e5650af3233/{SDIST}.tar.gz"
)
SHA256 = "631b96d57aaa278e715aad5fc1cec4eb7e1d742e69928b13d454bae4ddedbe73"


def unpack(archive: Path, directory: Path) -> Path:
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError("SMG source checksum mismatch")
    with tarfile.open(archive, mode="r:gz") as source:
        source.extractall(directory, filter="data")
    root = directory / SDIST
    # The upstream sdist omits both copies of the readme used by maturin.
    description = (root / "PKG-INFO").read_bytes().split(b"\n\n", 1)[1]
    for path in (root / "README.md", root / "bindings/python/README.md"):
        if not path.exists():
            path.write_bytes(description)
    return root


def prepare(root: Path) -> None:
    patch = HERE / "qwen3-duplicate-closer.patch"
    subprocess.run(["git", "apply", "--check", patch], cwd=root, check=True)
    subprocess.run(["git", "apply", patch], cwd=root, check=True)
    for path in (root / "pyproject.toml", root / "src/smg/version.py"):
        text = path.read_text()
        if text.count(f'"{PIN}"') != 1:
            raise ValueError(f"Unrecognized SMG version in {path}")
        path.write_text(text.replace(f'"{PIN}"', f'"{VERSION}"'))


def locked_dependencies(path: Path) -> set[tuple[str, str, str, str]]:
    items = tomllib.loads(path.read_text())["package"]
    return {
        (p["name"], p["version"], p["source"], p["checksum"])
        for p in items
        if "source" in p
    }


def build(root: Path, out: Path) -> Path:
    # Cargo prunes workspace-only crates missing from the packaged source.
    # Reject a resolution that introduces any new external version or checksum.
    lock = root / "Cargo.lock"
    before = locked_dependencies(lock)
    subprocess.run(
        ["cargo", "metadata", "--format-version", "1"],
        cwd=root,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    if not locked_dependencies(lock) <= before:
        raise ValueError("Cargo resolved dependencies outside the pinned SMG lockfile")
    # The upstream suite includes wall-clock bounds on large grammar walks.
    subprocess.run(
        [
            "cargo",
            "test",
            "--locked",
            "--release",
            "-p",
            "smg-symphony",
            "--lib",
            "--",
            "--test-threads=1",
        ],
        cwd=root,
        check=True,
    )
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        subprocess.run(
            [
                "maturin",
                "build",
                "--locked",
                "--release",
                "--compatibility",
                "linux",
                "--interpreter",
                sys.executable,
                "--out",
                temp,
            ],
            cwd=root,
            check=True,
        )
        (wheel,) = Path(temp).glob(f"tokenspeed_smg-{VERSION}-*.whl")
        with ZipFile(wheel) as z:
            if z.testzip() is not None or "smg/smg_rs.abi3.so" not in z.namelist():
                raise ValueError("Incomplete SMG wheel")
        out.mkdir(parents=True, exist_ok=True)
        target = out / wheel.name
        with target.open("xb") as dest, wheel.open("rb") as source:
            shutil.copyfileobj(source, dest)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sdist", type=Path, help="Use a local copy of the pinned source archive"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New wheel's destination directory"
    )
    args = parser.parse_args()
    package = tomllib.loads((HERE.parents[1] / "python/pyproject.toml").read_text())
    if f"tokenspeed-smg=={PIN}" not in package["project"]["dependencies"]:
        raise ValueError("Recheck the patch against the updated gateway dependency")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        archive = args.sdist
        if archive is None:
            archive = work / f"{SDIST}.tar.gz"
            with (
                urllib.request.urlopen(SOURCE_URL, timeout=120) as response,
                archive.open("xb") as destination,
            ):
                shutil.copyfileobj(response, destination)
        root = unpack(archive, work)
        prepare(root)
        wheel = build(root, args.out.resolve())
        print(wheel)


if __name__ == "__main__":
    main()
