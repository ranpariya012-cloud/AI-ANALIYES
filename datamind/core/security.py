"""Security guardrails: file validation, SQL read-only enforcement, formula-injection guard, and safe AST expression checks."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Iterable

ALLOWED_EXTENSIONS = {
    ".csv",
    ".tsv",
    ".xlsx",
    ".xls",
    ".json",
    ".parquet",
    ".db",
    ".sqlite",
    ".sqlite3",
}

FORBIDDEN_SQL_KEYWORDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "TRUNCATE",
    "REPLACE",
    "MERGE",
    "GRANT",
    "REVOKE",
    "ATTACH",
    "DETACH",
    "COPY",
    "EXPORT",
    "IMPORT",
    "PRAGMA",
    "VACUUM",
    "CALL",
    "EXEC",
    "EXECUTE",
    "LOAD",
    "INSTALL",
}

ALLOWED_SQL_STARTERS = ("SELECT", "WITH", "EXPLAIN", "DESCRIBE", "SHOW")

FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


class SecurityValidationError(ValueError):
    """Raised when an input violates security or safety policies."""


def sanitize_filename(filename: str) -> str:
    """Return a safe basename free of path traversal or control characters."""
    if not filename:
        raise SecurityValidationError("Filename cannot be empty.")
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    if not cleaned:
        raise SecurityValidationError("Filename contains no valid characters.")
    return cleaned


def validate_uploaded_file(
    filename: str, size_bytes: int, max_mb: int = 200
) -> str:
    """Validate uploaded file extension, name, and size."""
    if ".." in filename or "/" in filename or "\\" in filename:
        # Check basename only if browser sent full path, but reject explicit traversal
        if ".." in filename:
            raise SecurityValidationError("Path traversal detected in filename.")
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise SecurityValidationError(
            f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}"
        )
    max_bytes = max_mb * 1024 * 1024
    if size_bytes <= 0:
        raise SecurityValidationError("Uploaded file is empty.")
    if size_bytes > max_bytes:
        raise SecurityValidationError(
            f"File size ({size_bytes / (1024 * 1024):.1f} MB) exceeds limit ({max_mb} MB)."
        )
    return safe_name


def sanitize_path_within(base_dir: Path, target_name: str) -> Path:
    """Resolve target_name inside base_dir and prevent directory escape."""
    base_resolved = base_dir.resolve()
    safe_name = sanitize_filename(target_name)
    candidate = (base_resolved / safe_name).resolve()
    if not str(candidate).startswith(str(base_resolved)):
        raise SecurityValidationError("Resolved path escapes workspace directory.")
    return candidate


def _strip_sql_comments_and_strings(sql: str) -> str:
    """Remove SQL comments and string literals for keyword inspection."""
    no_block = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", " ", no_block)
    no_strings = re.sub(r"'(?:''|[^'])*'", " '' ", no_line)
    return no_strings


def validate_read_only_sql(sql: str) -> str:
    """Ensure SQL query is strictly read-only and single-statement."""
    if not sql or not sql.strip():
        raise SecurityValidationError("SQL query cannot be empty.")

    stripped = sql.strip()
    # Allow a single trailing semicolon, reject multiple statements
    if stripped.endswith(";"):
        stripped = stripped[:-1].strip()

    cleaned = _strip_sql_comments_and_strings(stripped)
    if ";" in cleaned:
        raise SecurityValidationError(
            "Multiple SQL statements are not allowed in SQL Lab."
        )

    tokens = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", cleaned.upper())
    if not tokens:
        raise SecurityValidationError("Could not parse SQL statement.")

    if tokens[0] not in ALLOWED_SQL_STARTERS:
        raise SecurityValidationError(
            f"Only read-only queries ({', '.join(ALLOWED_SQL_STARTERS)}) are permitted. Got '{tokens[0]}'."
        )

    for tok in tokens:
        if tok in FORBIDDEN_SQL_KEYWORDS:
            raise SecurityValidationError(
                f"Destructive or privileged SQL keyword '{tok}' is blocked in read-only mode."
            )

    return stripped


def neutralize_formula_value(val: object) -> object:
    """Prefix spreadsheet formula triggers to prevent CSV/Excel formula injection."""
    if isinstance(val, str) and val.startswith(FORMULA_PREFIXES):
        return "'" + val
    return val


def sanitize_dataframe_for_export(df):
    """Return a copy of DataFrame with string cells neutralized against formula injection."""
    out = df.copy()
    obj_cols = out.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        out[col] = out[col].map(neutralize_formula_value)
    return out


_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Call,
)

ALLOWED_EXPR_FUNCTIONS = {"abs", "round", "min", "max", "log", "log10", "sqrt", "exp"}


def validate_safe_expression(expr: str, allowed_columns: Iterable[str]) -> ast.Expression:
    """Parse and validate a calculated-column expression using an AST allowlist."""
    if not expr or not expr.strip():
        raise SecurityValidationError("Expression cannot be empty.")
    if len(expr) > 500:
        raise SecurityValidationError("Expression exceeds 500 character limit.")

    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise SecurityValidationError(f"Invalid expression syntax: {exc}") from exc

    allowed_cols = set(allowed_columns)
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise SecurityValidationError(
                f"Disallowed syntax element in expression: {type(node).__name__}"
            )
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_EXPR_FUNCTIONS:
                raise SecurityValidationError(
                    f"Disallowed function call. Allowed: {sorted(ALLOWED_EXPR_FUNCTIONS)}"
                )
        if isinstance(node, ast.Name):
            if node.id not in allowed_cols and node.id not in ALLOWED_EXPR_FUNCTIONS:
                raise SecurityValidationError(
                    f"Unknown identifier '{node.id}'. Use valid column names or allowed functions."
                )

    return tree
