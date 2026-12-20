"""List the globals a PyTorch checkpoint's pickle imports, from the first bytes of the file.

Nothing is unpickled: pickletools only decodes opcodes.
"""
from __future__ import annotations

import io
import pickletools
import struct


def pickle_starts(buf: bytes) -> list[int]:
    """Offsets where pickle streams begin in a torch checkpoint head."""
    if buf[:4] == b"PK\x03\x04":  # zip container (torch >= 1.6): data.pkl is a stored entry
        out, pos = [], 0
        while buf[pos:pos + 4] == b"PK\x03\x04" and pos + 30 <= len(buf):
            method, = struct.unpack("<H", buf[pos + 8:pos + 10])
            csize, = struct.unpack("<I", buf[pos + 18:pos + 22])
            n, m = struct.unpack("<HH", buf[pos + 26:pos + 30])
            name = buf[pos + 30:pos + 30 + n].decode("utf-8", "replace")
            data = pos + 30 + n + m
            if name.endswith(".pkl") and method == 0:
                out.append(data)
            if csize in (0, 0xFFFFFFFF):
                break
            pos = data + csize
        return out
    return [0]  # legacy format: several pickles back to back


def globals_in(buf: bytes) -> dict:
    """{'globals': sorted list of 'module name', 'complete': bool, 'format': 'zip'|'legacy'|'unknown'}"""
    fmt = "zip" if buf[:4] == b"PK\x03\x04" else ("legacy" if buf[:1] == b"\x80" else "unknown")
    found: set[str] = set()
    complete = False
    for start in pickle_starts(buf):
        bio = io.BytesIO(buf[start:])
        streams = 0
        try:
            while streams < (1 if fmt == "zip" else 8):
                strings: list = []
                for op, arg, _ in pickletools.genops(bio):
                    if op.name == "GLOBAL":
                        found.add(arg)
                    elif op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
                        strings.append(arg)
                    elif op.name == "STACK_GLOBAL" and len(strings) >= 2:
                        found.add(f"{strings[-2]} {strings[-1]}")
                streams += 1
                complete = True
                if fmt != "zip" and streams >= 4 and found:
                    break
        except Exception:
            # ran off the end of the head, or reached tensor bytes after the last legacy pickle
            if fmt == "zip":
                complete = False
    if fmt == "unknown":
        complete = False
    return {"globals": sorted(found), "complete": complete, "format": fmt}
