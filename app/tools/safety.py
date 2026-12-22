"""Static safety scanner for AI-generated Python scripts.

Remember (Part 8.3): This scan is a filter, not a perfect wall.
The Docker sandbox limits (--network none, memory, CPU, timeout, read-only data)
are the real wall. Always use both together.
"""

from __future__ import annotations

import ast
from typing import Dict, List

# Substring checks (matches Appendix A.4 and Part 8.3 Rule 5)
BLOCKED_PATTERNS = [
    "os.system",
    "os.popen",
    "os.exec",
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "os.environ",
    "os.getenv",
    "subprocess",
    "socket",
    "requests",
    "urllib",
    "http.client",
    "httpx",
    "ftplib",
    "smtplib",
    "shutil.rmtree",
    "__import__",
    "eval(",
    "exec(",
    "compile(",
    "ctypes",
    "multiprocessing",
    "pty",
    "paramiko",
]

BLOCKED_IMPORTS = {
    "subprocess",
    "socket",
    "requests",
    "urllib",
    "urllib3",
    "httpx",
    "http",
    "ftplib",
    "smtplib",
    "ssl",
    "telnetlib",
    "ctypes",
    "pty",
    "paramiko",
    "webbrowser",
    "xmlrpc",
    "asyncio.subprocess",
}

BLOCKED_CALL_NAMES = {"eval", "exec", "__import__", "compile", "breakpoint", "input"}

BLOCKED_OS_ATTRS = {
    "system",
    "popen",
    "execv",
    "execl",
    "execlp",
    "execvp",
    "spawnl",
    "spawnv",
    "remove",
    "unlink",
    "rmdir",
    "removedirs",
    "environ",
    "getenv",
    "kill",
}

BLOCKED_SHUTIL_ATTRS = {"rmtree", "move"}

ALLOWED_PATH_PREFIXES = ("/work", "/data/input.csv", "./", "work/")


def _is_unsafe_path_literal(val: str) -> bool:
    """Return True if an absolute path literal escapes /work or /data/input.csv."""
    if not val:
        return False
    stripped = val.strip()
    # Allow Unix paths inside /work or exact /data/input.csv or /data/
    if stripped.startswith("/"):
        if stripped.startswith("/work") or stripped.startswith("/data"):
            # Block path traversal like /work/../etc/passwd
            if ".." in stripped.split("/"):
                return True
            return False
        return True
    # Block Windows drive letters or parent traversal
    if len(stripped) >= 2 and stripped[1] == ":" and stripped[0].isalpha():
        return True
    if ".." in stripped.replace("\\", "/").split("/"):
        return True
    return False


def check_code_safety(code: str) -> Dict[str, object]:
    """Scan generated Python code for unsafe operations.

    Returns {"safe": bool, "reasons": list[str]}.
    """
    reasons: List[str] = []
    if not isinstance(code, str) or not code.strip():
        return {"safe": False, "reasons": ["empty script"]}

    # 1. Substring scan (fast baseline check)
    for pattern in BLOCKED_PATTERNS:
        if pattern in code:
            reasons.append(f"blocked pattern: {pattern}")

    # 2. AST inspection (catches aliased imports & indirect calls)
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        # Let syntax errors go to the sandbox/fix loop only if no unsafe text matched,
        # OR flag clearly so Coder fixes syntax immediately.
        if not reasons:
            return {"safe": True, "reasons": [], "syntax_warning": str(exc)}
        return {"safe": False, "reasons": sorted(set(reasons))}

    for node in ast.walk(tree):
        # Block forbidden imports
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if alias.name in BLOCKED_IMPORTS or root_pkg in BLOCKED_IMPORTS:
                    reasons.append(f"blocked import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root_pkg = mod.split(".")[0]
            if mod in BLOCKED_IMPORTS or root_pkg in BLOCKED_IMPORTS:
                reasons.append(f"blocked import from: {mod}")
            if root_pkg == "os":
                for alias in node.names:
                    if alias.name in BLOCKED_OS_ATTRS:
                        reasons.append(f"blocked os import: {alias.name}")
            if root_pkg == "shutil":
                for alias in node.names:
                    if alias.name in BLOCKED_SHUTIL_ATTRS:
                        reasons.append(f"blocked shutil import: {alias.name}")

        # Block dangerous builtins & attribute calls
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in BLOCKED_CALL_NAMES:
                    reasons.append(f"blocked call: {node.func.id}()")
                if node.func.id == "open" and node.args:
                    first = node.args[0]
                    if isinstance(first, ast.Constant) and isinstance(first.value, str):
                        if _is_unsafe_path_literal(first.value):
                            reasons.append(f"blocked open() outside /work: {first.value}")
                        # Block writing into /data
                        if first.value.startswith("/data") and len(node.args) >= 2:
                            mode = node.args[1]
                            if isinstance(mode, ast.Constant) and isinstance(mode.value, str):
                                if any(m in mode.value for m in ("w", "a", "x", "+")):
                                    reasons.append("blocked write mode on read-only /data")
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if isinstance(node.func.value, ast.Name):
                    obj = node.func.value.id
                    if obj == "os" and attr in BLOCKED_OS_ATTRS:
                        reasons.append(f"blocked call: os.{attr}")
                    if obj == "shutil" and attr in BLOCKED_SHUTIL_ATTRS:
                        reasons.append(f"blocked call: shutil.{attr}")
                    if obj == "importlib" and attr == "import_module":
                        reasons.append("blocked call: importlib.import_module")

        # Block reading os.environ without calling it
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "os" and node.attr in BLOCKED_OS_ATTRS:
                reasons.append(f"blocked attribute: os.{node.attr}")

    deduped = sorted(set(reasons))
    return {"safe": len(deduped) == 0, "reasons": deduped}
