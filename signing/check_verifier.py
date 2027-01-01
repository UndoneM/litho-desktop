"""Exercise the same LIEF APIs as production before requesting a signature."""
from pathlib import Path

from compare_payload import lief


def main() -> None:
    inputs = Path(__file__).resolve().parents[1] / "tmp/v221/signing-input/App"
    for relative in ("计算光刻研究工具.exe", "_internal/gds_preview.exe"):
        raw = (inputs / relative).read_bytes()
        image = lief.PE.parse(raw + b"\0" * (-len(raw) % 8))
        if image is None or image.has_signatures or len(image.signatures):
            raise ValueError(f"Not an unsigned PE file: {relative}")
        if len(image.authentihash_sha256) != 32 or not lief.PE.ALGORITHMS.SHA_256:
            raise ValueError(f"Cannot compute SHA-256 Authenticode digest: {relative}")
        if image.verify_signature() == lief.PE.Signature.VERIFICATION_FLAGS.OK:
            raise ValueError(f"Verifier accepted unsigned file: {relative}")
        print(f"Verifier rejected unsigned input as expected: {relative}")


if __name__ == "__main__":
    main()
