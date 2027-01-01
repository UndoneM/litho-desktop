"""Refuse to substitute any payload other than the one submitted to the signing service."""
from pathlib import Path
import sys

import lief


def compare(original: Path, signed: Path) -> None:
    raw = original.read_bytes()
    # Authenticode pads an unsigned image to an eight-byte boundary before signing.
    before = lief.PE.parse(raw + b'\0' * (-len(raw) % 8))
    after = lief.PE.parse(signed.read_bytes())
    if before is None or after is None or before.has_signatures:
        raise ValueError(f'Expected an unsigned Windows PE as input: {original.name}')
    if len(after.signatures) != 1 or after.signatures[0].digest_algorithm != lief.PE.ALGORITHMS.SHA_256:
        raise ValueError(f'Expected a single SHA-256 signature: {signed.name}')
    if after.verify_signature() != lief.PE.Signature.VERIFICATION_FLAGS.OK:
        raise ValueError(f'Invalid embedded signature: {signed.name}')
    if before.authentihash_sha256 != after.authentihash_sha256:
        raise ValueError(f'Signed payload differs from the build: {signed.name}')


if __name__ == '__main__':
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
