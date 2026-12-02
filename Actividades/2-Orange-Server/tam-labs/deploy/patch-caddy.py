#!/usr/bin/env python3
"""Add the /tam/* route to the status site, preserving the rest of the Caddyfile."""

from __future__ import annotations

import pathlib
import sys

OLD = "\treverse_proxy 127.0.0.1:8002"
NEW = """\troute {
\t\tredir /tam /tam/ 308
\t\thandle_path /tam/* {
\t\t\treverse_proxy 127.0.0.1:8003
\t\t}
\t\treverse_proxy 127.0.0.1:8002
\t}"""


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: patch-caddy.py /etc/caddy/Caddyfile", file=sys.stderr)
        return 2
    path = pathlib.Path(sys.argv[1])
    text = path.read_text()
    if "handle_path /tam/*" in text:
        print("already patched")
        return 0
    count = text.count(OLD)
    if count != 1:
        print(f"expected exactly one '127.0.0.1:8002' proxy, found {count}", file=sys.stderr)
        return 1
    path.write_text(text.replace(OLD, NEW))
    print("patched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
