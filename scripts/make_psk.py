#!/usr/bin/env python3
"""Generate a 32-byte pre-shared key. Copy the SAME file to the server and every client."""
import os
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "psk.bin"
with open(path, "wb") as f:
    f.write(os.urandom(32))
os.chmod(path, 0o600)
print(f"wrote {path}")
