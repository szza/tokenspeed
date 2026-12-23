# Qwen3 repeated closing tokens

An answer can contain a second `</think>` token after the model has already
finished reasoning. The engine must keep the sampled token in the sequence.
Masking it before sampling can redirect generation into an unrelated prefix.
Treating it as EOS can cut off the rest of the answer.

TokenSpeed uses the external `tokenspeed-smg` package to turn token IDs into
chat responses. The source patch here changes its Symphony parser. After a
generated single token ends reasoning, another occurrence of that same token
in the same Qwen3 content section is counted as a wrapper. The parser stays
in content and retains text on both sides. A token sequence spelling the
same text, a different token ID, and a quoted string in a structured JSON
answer remain visible. Tool arguments and other formats keep their own rules.

The parser cannot distinguish a deliberate use of the identical control token
from an accidental repetition in plain text. It also preserves repeated answer
text. The change adds no model passes, alters no sampling parameters, and
leaves the finish reason and completion token count with the engine.

## Build and install

Use a Linux builder with Python 3.12, Git, stable Rust, a C/C++ toolchain,
OpenSSL headers, libclang, pkg-config and protoc. Run from the repository root
in an environment with TokenSpeed and its dependencies installed.

```sh
python -m pip install 'maturin>=1.0,<2'
python tools/smg/build.py --out dist
python -m pip install --no-deps --force-reinstall dist/tokenspeed_smg-1.17.1.post20261217+qwen3.1-*.whl
python -c 'from importlib.metadata import version; print(version("tokenspeed-smg"))'
```

The builder checks the pinned source archive and the versions and checksums
of all external Cargo packages. It applies the patch, runs the Symphony unit
suite and builds a Linux wheel for the build host's architecture. To reuse
a downloaded source archive, add
`--sdist /path/to/tokenspeed_smg-1.17.1.post20261217.tar.gz`. Use a clean
output directory for a rebuild.

The installed version should be `1.17.1.post20261217+qwen3.1`. A fresh
installation of `./python` alone resolves the public wheel without this
patch. For a new environment, pass both `./python` and the local wheel to
the same pip install command. Restart the gateway to load the extension.

## Verify

```sh
python -m pytest -q tools/smg/test_gateway.py
cd tokenspeed-engine
cargo test --locked -p ts-grammar -p ts-control --lib
```

The HTTP tests start the real `ts serve` launcher and SMG with a scripted
ZMQ worker. They exercise streaming and non-streaming responses with normal
text, a repeated closing token, and a literal split across ordinary tokens.
No weights are loaded. The launcher still needs a supported platform and
matching TokenSpeed kernel packages. The engine tests cover token delivery,
reasoning usage and speculative rollback.

To restore the stock gateway, reinstall `tokenspeed-smg==1.17.1.post20261217`
from the public index in a clean environment and restart the gateway.
