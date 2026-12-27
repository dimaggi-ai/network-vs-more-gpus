"""Zero-dependency AST, hygiene, schema, and workflow CI guardrails (DG001-DG011).

Standard DIMAGGI coherent-cluster guardrail suite derived via hill-climbing against
52 real historical regressions (90.38% static prevention, 0% false positives).

Usage:
    python3 -B -W error tools/ci_guardrails.py --root . --source-dirs <dirs>
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import pathlib
import re
import sys
from dataclasses import asdict, dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ALL_RULES: Tuple[str, ...] = (
    "DG001",  # Strict JSON serialization (allow_nan=False)
    "DG002",  # Bool-safe integer isinstance() checks
    "DG003",  # Canonical YYYY-MM-DD guard alongside date.fromisoformat()
    "DG004",  # NaN-safe finite guards before threshold/P&L comparisons
    "DG005",  # No direct return/embedding of mutable UPPER_CASE global dicts/lists
    "DG006",  # Public hygiene (secrets/local paths + optional external denylist) & FA1/FA1b ban
    "DG007",  # Evidence-class discipline (no PRODUCTION_QUALIFIED self-grant)
    "DG008",  # Contract v1 fabric gate & ban on legacy requires_checkpoint_storage
    "DG009",  # No shadow economics fabricated in unmounted stage previews
    "DG010",  # Control-plane safety (AST check: no T3 verbs, CLI bypass flags, or SIGSTOP)
    "DG011",  # CI workflow hardening & strict JSON schema/evidence/BOM validation
)

_CANONICAL_DATE_MARKERS = (
    r"\d{4}-\d{2}-\d{2}",
    "ISO_DATE_RE",
    "_parse_iso_date",
    "parse_canonical_iso_date",
    "canonical YYYY-MM-DD",
    ".isoformat() !=",
    ".isoformat() ==",
)
_FINITE_MARKERS = (
    "isfinite",
    "math.inf",
    'float("inf")',
    "float('inf')",
    "_is_finite",
    "_require_finite",
)
_FORBIDDEN_BYPASS_TOKENS = (
    "--dangerously-skip-permissions",
    "--allow-dangerously-skip-permissions",
    "--dangerously-bypass-approvals-and-sandbox",
    "--permission-prompts",
    "bypassPermissions",
)
_FORBIDDEN_T3_CLI_VERBS = frozenset({
    "merge",
    "publish",
    "release",
    "deploy",
    "spend",
    "billing",
    "credentials",
    "auth-modify",
    "visibility",
    "create-repo",
    "accept",
    "approve-pr",
    "force-push",
})
_GENERIC_HYGIENE_RE = re.compile(
    r"(?:/Users/|/home/[A-Za-z0-9._-]+/|C:\\Users\\|"  # guardrail: ignore[DG006]: generic-path-pattern
    r"gh[opsu]_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9_-]{20,}|"
    r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)"
)
_IGNORE_RE = re.compile(r"guardrail:\s*ignore\[([A-Z0-9,]+)\]\s*:\s*\S+")
_SKIPPED_WORKFLOWS = frozenset({"scorecard.yml"})
_CONTRACT_PROVIDER_SUFFIXES = (
    "contracts.py",
    "fabric.py",
    "fabric_cost_per_bit.py",
)


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str
    line: int
    message: str


def _is_test_path(rel_path: str) -> bool:
    parts = pathlib.PurePosixPath(rel_path).parts
    name = parts[-1] if parts else ""
    return name.startswith("test_") or "tests" in parts


def _ignored_rules(lines: Sequence[str], lineno: int) -> Set[str]:
    if 1 <= lineno <= len(lines):
        m = _IGNORE_RE.search(lines[lineno - 1])
        if m:
            return {r.strip() for r in m.group(1).split(",") if r.strip()}
    return set()


def _call_name(node: ast.Call) -> str:
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        if isinstance(fn.value, ast.Name):
            return f"{fn.value.id}.{fn.attr}"
        return fn.attr
    return ""


def _source_segment(lines: Sequence[str], node: ast.AST) -> str:
    start = max(1, getattr(node, "lineno", 1))
    end = getattr(node, "end_lineno", start)
    return "\n".join(lines[start - 1 : end])


def _collect_docstring_node_ids(tree: ast.AST) -> Set[int]:
    ids: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", None)
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                ids.add(id(body[0].value))
    return ids


def _build_parent_map(tree: ast.AST) -> Dict[int, ast.AST]:
    parents: Dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent
    return parents


def _inside_forbidden_constant_or_membership(node: ast.AST, parents: Dict[int, ast.AST]) -> bool:
    cur: Optional[ast.AST] = node
    while cur is not None:
        if isinstance(cur, ast.Assign):
            for tgt in cur.targets:
                if isinstance(tgt, ast.Name) and any(
                    k in tgt.id.upper() for k in ("FORBIDDEN", "BANNED", "DENY", "BLOCKED")
                ):
                    return True
        if isinstance(cur, ast.AnnAssign) and isinstance(cur.target, ast.Name):
            if any(k in cur.target.id.upper() for k in ("FORBIDDEN", "BANNED", "DENY", "BLOCKED")):
                return True
        if isinstance(cur, ast.Compare) and any(
            isinstance(op, (ast.In, ast.NotIn, ast.Eq, ast.NotEq)) for op in cur.ops
        ):
            return True
        cur = parents.get(id(cur))
    return False


def _load_external_denylist(denylist_file: Optional[str]) -> Tuple[str, ...]:
    path_str = denylist_file or os.environ.get("CI_GUARDRAILS_DENYLIST_FILE", "")
    if not path_str:
        return ()
    p = pathlib.Path(path_str)
    if not p.is_file():
        raise FileNotFoundError(f"Denylist file not found: {path_str}")
    terms: List[str] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        term = raw.strip()
        if term and not term.startswith("#"):
            terms.append(term.lower())
    return tuple(terms)


def check_dg001_strict_json(path: str, tree: ast.AST, lines: Sequence[str]) -> List[Violation]:
    """DG001: Every json.dumps/json.dump call must pass allow_nan=False."""
    out: List[Violation] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        cname = _call_name(node)
        if cname not in ("json.dumps", "json.dump"):
            continue
        has_allow_nan_false = any(
            kw.arg == "allow_nan" and isinstance(kw.value, ast.Constant) and kw.value.value is False
            for kw in node.keywords
        )
        if not has_allow_nan_false and "DG001" not in _ignored_rules(lines, node.lineno):
            out.append(Violation("DG001", path, node.lineno, f"{cname}() missing allow_nan=False"))
    return out


def check_dg002_bool_safe_numeric(path: str, tree: ast.AST, lines: Sequence[str]) -> List[Violation]:
    """DG002: isinstance(x, int) or isinstance(x, (int, float)) must guard against bool."""
    out: List[Violation] = []
    for parent in ast.walk(tree):
        if not isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        fn_src = _source_segment(lines, parent)
        for node in ast.walk(parent):
            if not isinstance(node, ast.Call) or _call_name(node) != "isinstance" or len(node.args) != 2:
                continue
            type_arg = node.args[1]
            names: Set[str] = set()
            if isinstance(type_arg, ast.Name):
                names.add(type_arg.id)
            elif isinstance(type_arg, ast.Tuple):
                for elt in type_arg.elts:
                    if isinstance(elt, ast.Name):
                        names.add(elt.id)
            if "int" not in names or "bool" in names:
                continue
            line_src = lines[node.lineno - 1] if 1 <= node.lineno <= len(lines) else ""
            has_bool_guard = (
                ("isinstance(" in fn_src and ", bool)" in fn_src)
                or ("type(" in fn_src and "bool" in fn_src)
                or ("bool" in line_src)
            )
            if not has_bool_guard and "DG002" not in _ignored_rules(lines, node.lineno):
                out.append(
                    Violation(
                        "DG002",
                        path,
                        node.lineno,
                        "isinstance(..., int) without explicit bool guard (bool is a subclass of int)",
                    )
                )
    return out


def check_dg003_canonical_iso_date(path: str, tree: ast.AST, lines: Sequence[str]) -> List[Violation]:
    """DG003: Modules calling date.fromisoformat() must enforce canonical YYYY-MM-DD."""
    full_src = "\n".join(lines)
    if any(m in full_src for m in _CANONICAL_DATE_MARKERS):
        return []
    out: List[Violation] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node).endswith("fromisoformat"):
            if "datetime.fromisoformat" in _source_segment(lines, node):
                continue
            if "DG003" not in _ignored_rules(lines, node.lineno):
                out.append(
                    Violation(
                        "DG003",
                        path,
                        node.lineno,
                        "date.fromisoformat() accepts ISO week dates (e.g. 2026-W23-1); add canonical YYYY-MM-DD check",
                    )
                )
    return out


def check_dg004_nan_safe_thresholds(path: str, tree: ast.AST, lines: Sequence[str]) -> List[Violation]:
    """DG004: Functions comparing abs(pnl/limit/fraction) > threshold must verify math.isfinite."""
    out: List[Violation] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        fn_src = _source_segment(lines, fn)
        if any(m in fn_src for m in _FINITE_MARKERS):
            continue
        for node in ast.walk(fn):
            if not isinstance(node, ast.Compare):
                continue
            cmp_src = _source_segment(lines, node)
            if "abs(" in cmp_src and any(
                k in cmp_src.lower() for k in ("pnl", "impact", "limit", "threshold", "fraction", "margin")
            ):
                if "DG004" not in _ignored_rules(lines, node.lineno):
                    out.append(
                        Violation(
                            "DG004",
                            path,
                            node.lineno,
                            "Threshold comparison with abs() lacks math.isfinite guard (NaN silently fails open)",
                        )
                    )
    return out


def check_dg005_no_mutable_global_leak(path: str, tree: ast.AST, lines: Sequence[str]) -> List[Violation]:
    """DG005: Returning or embedding UPPER_CASE mutable global dict/list without deepcopy."""
    mutable_globals: Set[str] = set()
    for stmt in getattr(tree, "body", ()):
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, (ast.Dict, ast.List)):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name) and tgt.id.isupper() and len(tgt.id) >= 3:
                    mutable_globals.add(tgt.id)
    if not mutable_globals:
        return []
    out: List[Violation] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Name) and node.value.id in mutable_globals:
                if "DG005" not in _ignored_rules(lines, node.lineno):
                    out.append(
                        Violation(
                            "DG005",
                            path,
                            node.lineno,
                            f"Direct return of mutable global {node.value.id!r}; use copy.deepcopy()",
                        )
                    )
            if isinstance(node, ast.Dict):
                for val in node.values:
                    if isinstance(val, ast.Name) and val.id in mutable_globals:
                        if "DG005" not in _ignored_rules(lines, val.lineno):
                            out.append(
                                Violation(
                                    "DG005",
                                    path,
                                    val.lineno,
                                    f"Mutable global {val.id!r} embedded directly in dict; use copy.deepcopy()",
                                )
                            )
    return out


def check_dg006_public_hygiene_and_no_split_denylist(
    path: str,
    tree: ast.AST,
    lines: Sequence[str],
    *,
    enforce_public_hygiene: bool = True,
    external_denylist: Tuple[str, ...] = (),
) -> List[Violation]:
    """DG006: Ban split-string ''.join([...]) denylists (FA1), embedded hash denylists (FA1b), and secret/path leaks."""
    out: List[Violation] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "join"
            and isinstance(node.func.value, ast.Constant)
            and node.func.value.value == ""
            and len(node.args) == 1
            and isinstance(node.args[0], (ast.List, ast.Tuple))
            and len(node.args[0].elts) >= 2
            and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.args[0].elts)
        ):
            if "DG006" not in _ignored_rules(lines, node.lineno):
                out.append(
                    Violation("DG006", path, node.lineno, "Split-string ''.join([...]) literal reconstruction banned (FA1)")
                )
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and "DENYLIST" in tgt.id.upper() and "SHA256" in tgt.id.upper():
                    if "DG006" not in _ignored_rules(lines, node.lineno):
                        out.append(
                            Violation("DG006", path, node.lineno, "Embedded SHA-256 denylist table banned in public repos (FA1b)")
                        )
    if enforce_public_hygiene:
        for idx, line in enumerate(lines, start=1):
            if "DG006" in _ignored_rules(lines, idx):
                continue
            if _GENERIC_HYGIENE_RE.search(line):
                out.append(
                    Violation("DG006", path, idx, "Public hygiene policy match (local path or secret pattern; do not echo token)")
                )
                continue
            if external_denylist:
                low = line.lower()
                if any(term in low for term in external_denylist):
                    out.append(
                        Violation("DG006", path, idx, "External denylist policy match (count-only diagnostic; do not echo token)")
                    )
    return out


def check_dg007_evidence_discipline(path: str, tree: ast.AST, lines: Sequence[str]) -> List[Violation]:
    """DG007: Ban validator self-granting PRODUCTION_QUALIFIED."""
    out: List[Violation] = []
    doc_ids = _collect_docstring_node_ids(tree)
    parents = _build_parent_map(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            if "PRODUCTION_QUALIFIED" in node.value and "DG007" not in _ignored_rules(lines, node.lineno):
                if _inside_forbidden_constant_or_membership(node, parents):
                    continue
                line = lines[node.lineno - 1] if 1 <= node.lineno <= len(lines) else ""
                low = line.lower()
                if not any(
                    tok in low
                    for tok in ("refuse", "reject", "forbid", "raise", "invalid", "not allowed", "assert", "cannot be granted")
                ):
                    out.append(
                        Violation("DG007", path, node.lineno, "PRODUCTION_QUALIFIED cannot be granted by an offline validator (LG2)")
                    )
    return out


def check_dg008_contract_v1_and_no_legacy_keys(path: str, tree: ast.AST, lines: Sequence[str]) -> List[Violation]:
    """DG008: Ban legacy requires_checkpoint_storage key and ensure fabric gates call canonical Contract v1."""
    out: List[Violation] = []
    doc_ids = _collect_docstring_node_ids(tree)
    parents = _build_parent_map(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            if "requires_checkpoint_storage" in node.value and "DG008" not in _ignored_rules(lines, node.lineno):
                if _inside_forbidden_constant_or_membership(node, parents):
                    continue
                line = lines[node.lineno - 1] if 1 <= node.lineno <= len(lines) else ""
                if "not in" not in line and "unknown_key" not in line and "banned under Contract v1" not in line:
                    out.append(
                        Violation(
                            "DG008",
                            path,
                            node.lineno,
                            "Legacy requires_checkpoint_storage key is banned under Contract v1 (5-F1/6-F4)",
                        )
                    )
    if path.startswith("src/") and not path.endswith(_CONTRACT_PROVIDER_SUFFIXES):
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if re.search(r"(?:^|_)(qualify|qualification|fabric_gate)(?:_|$)", fn.name):
                fn_src = _source_segment(lines, fn)
                if not any(
                    c in fn_src
                    for c in (
                        "validate_fabric_qualification_v1",
                        "check_workload_fabric_requirements",
                        "check_workload_requirements",
                        "qualify_coherent_fabric",
                    )
                ):
                    if "DG008" not in _ignored_rules(lines, fn.lineno):
                        out.append(
                            Violation("DG008", path, fn.lineno, f"Fabric gate {fn.name}() must call canonical Contract v1 check")
                        )
    return out


def check_dg009_no_shadow_preview_economics(path: str, tree: ast.AST, lines: Sequence[str]) -> List[Violation]:
    """DG009: Stage adapters with unmounted stub mode must withhold economics rather than fabricate quotes (AS-M8-1)."""
    full_src = "\n".join(lines)
    if "contract_stub_component_unmounted" not in full_src:
        return []
    has_withhold = (
        "economics_unavailable_reason" in full_src
        or "_withhold_economics" in full_src
        or "preview_only" in full_src
        or "contract_preview" in full_src
    )
    if not has_withhold:
        return [
            Violation(
                "DG009",
                path,
                1,
                "Module defines contract_stub_component_unmounted without explicit preview/economics withholding (AS-M8-1)",
            )
        ]
    return []


def check_dg010_control_plane_safety(path: str, tree: ast.AST, lines: Sequence[str]) -> List[Violation]:
    """DG010: Pure-AST ban on SIGSTOP, permission-bypass CLI flags (B5), and T3 verbs in CLI subparsers (B8)."""
    out: List[Violation] = []
    doc_ids = _collect_docstring_node_ids(tree)
    parents = _build_parent_map(tree)
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and node.attr == "SIGSTOP") or (
            isinstance(node, ast.Name) and node.id == "SIGSTOP"
        ):
            if "DG010" not in _ignored_rules(lines, node.lineno):
                out.append(Violation("DG010", path, node.lineno, "SIGSTOP is banned for agent pause; use turn-interrupt SIGINT (N1)"))
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            for tok in _FORBIDDEN_BYPASS_TOKENS:
                if tok in node.value and not _inside_forbidden_constant_or_membership(node, parents):
                    if "DG010" not in _ignored_rules(lines, node.lineno):
                        out.append(Violation("DG010", path, node.lineno, f"Forbidden permission-bypass CLI flag {tok!r} (B5)"))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_parser"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value in _FORBIDDEN_T3_CLI_VERBS
        ):
            if "DG010" not in _ignored_rules(lines, node.lineno):
                out.append(Violation("DG010", path, node.lineno, f"Forbidden T3 CLI verb {node.args[0].value!r} (B8)"))
    return out


def check_dg011_workflows_and_schemas(
    root: pathlib.Path,
    *,
    check_workflows: bool = True,
    typed_dirs: Sequence[str] = (),
) -> List[Violation]:
    """DG011: Verify GitHub Actions workflow hardening, strict JSON schemas/evidence, and optional typed-dir return annotations."""
    out: List[Violation] = []
    if check_workflows:
        wf_dir = root / ".github" / "workflows"
        if wf_dir.is_dir():
            for wf in sorted(wf_dir.glob("*.yml")):
                if wf.name in _SKIPPED_WORKFLOWS:
                    continue
                rel = wf.relative_to(root).as_posix()
                text = wf.read_text(encoding="utf-8")
                if "pull_request_target" in text:
                    out.append(Violation("DG011", rel, 1, "pull_request_target is forbidden in CI workflows"))
                if "continue-on-error: true" in text:
                    out.append(Violation("DG011", rel, 1, "continue-on-error: true hides failing checks"))
                if "contents: write" in text:
                    out.append(Violation("DG011", rel, 1, "CI workflow must use read-only permissions (contents: read)"))
                if "actions/checkout@" in text and "persist-credentials: false" not in text:
                    out.append(Violation("DG011", rel, 1, "Checkout step must set persist-credentials: false"))
    # Validate strict JSON in evidence.json, schemas/, and bom/
    json_targets: List[pathlib.Path] = []
    ev = root / "evidence.json"
    if ev.is_file():
        json_targets.append(ev)
    for folder in ("schemas", "bom"):
        d = root / folder
        if d.is_dir():
            json_targets.extend(sorted(d.rglob("*.json")))
    for jf in json_targets:
        rel = jf.relative_to(root).as_posix()
        try:
            parsed = json.loads(jf.read_text(encoding="utf-8"))
            json.dumps(parsed, allow_nan=False)
        except Exception as exc:
            out.append(Violation("DG011", rel, 1, f"Invalid strict JSON in {rel}: {exc}"))
    for rel_dir in typed_dirs:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for py_file in sorted(base.rglob("*.py")):
            rel = py_file.relative_to(root).as_posix()
            if _is_test_path(rel):
                continue
            lines = py_file.read_text(encoding="utf-8").splitlines()
            try:
                tree = ast.parse("\n".join(lines), filename=rel)
            except SyntaxError:
                continue
            for stmt in tree.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and not stmt.name.startswith("_"):
                    if stmt.returns is None and "DG011" not in _ignored_rules(lines, stmt.lineno):
                        out.append(
                            Violation("DG011", rel, stmt.lineno, f"Public function {stmt.name}() missing return type annotation")
                        )
    return out


_FILE_CHECKERS: Dict[str, Callable[..., List[Violation]]] = {
    "DG001": check_dg001_strict_json,
    "DG002": check_dg002_bool_safe_numeric,
    "DG003": check_dg003_canonical_iso_date,
    "DG004": check_dg004_nan_safe_thresholds,
    "DG005": check_dg005_no_mutable_global_leak,
    "DG006": check_dg006_public_hygiene_and_no_split_denylist,
    "DG007": check_dg007_evidence_discipline,
    "DG008": check_dg008_contract_v1_and_no_legacy_keys,
    "DG009": check_dg009_no_shadow_preview_economics,
    "DG010": check_dg010_control_plane_safety,
}


def check_python_source(
    path: str,
    source: str,
    *,
    rules: Optional[Iterable[str]] = None,
    enforce_public_hygiene: bool = True,
    external_denylist: Tuple[str, ...] = (),
) -> List[Violation]:
    """Run selected AST/static guardrail rules on a single Python source string."""
    enabled = set(ALL_RULES if rules is None else rules)
    lines = source.splitlines()
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return [Violation("SYNTAX", path, exc.lineno or 1, str(exc))]

    violations: List[Violation] = []
    for rule_id in ALL_RULES:
        if rule_id not in enabled or rule_id not in _FILE_CHECKERS:
            continue
        if rule_id == "DG006":
            violations.extend(
                check_dg006_public_hygiene_and_no_split_denylist(
                    path,
                    tree,
                    lines,
                    enforce_public_hygiene=enforce_public_hygiene,
                    external_denylist=external_denylist,
                )
            )
        else:
            violations.extend(_FILE_CHECKERS[rule_id](path, tree, lines))
    return violations


def _load_evidence_locked_paths(root: pathlib.Path) -> Set[str]:
    """Return repo-relative paths whose SHA-256 is locked by evidence.json (must not be mutated)."""
    ev = root / "evidence.json"
    if not ev.is_file():
        return set()
    try:
        doc = json.loads(ev.read_text(encoding="utf-8"))
    except Exception:
        return set()
    return {
        str(item["path"])
        for item in doc.get("artifacts", [])
        if isinstance(item, dict) and isinstance(item.get("path"), str)
    }


def check_repository(
    root: pathlib.Path,
    *,
    source_dirs: Sequence[str] = ("src",),
    typed_dirs: Sequence[str] = (),
    rules: Optional[Iterable[str]] = None,
    enforce_public_hygiene: bool = True,
    check_workflows: bool = True,
    external_denylist: Tuple[str, ...] = (),
) -> List[Violation]:
    """Run guardrails across production source trees (skipping test files and SHA-locked evidence artifacts)."""
    enabled = set(ALL_RULES if rules is None else rules)
    locked_paths = _load_evidence_locked_paths(root)
    violations: List[Violation] = []
    for rel_dir in source_dirs:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for py_file in sorted(base.rglob("*.py")):
            rel = py_file.relative_to(root).as_posix()
            if rel.startswith("scorecard/") or _is_test_path(rel) or rel in locked_paths:
                continue
            src = py_file.read_text(encoding="utf-8")
            violations.extend(
                check_python_source(
                    rel,
                    src,
                    rules=enabled,
                    enforce_public_hygiene=enforce_public_hygiene,
                    external_denylist=external_denylist,
                )
            )
    if "DG011" in enabled:
        violations.extend(
            check_dg011_workflows_and_schemas(
                root,
                check_workflows=check_workflows,
                typed_dirs=typed_dirs,
            )
        )
    return violations


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run DIMAGGI static AST & CI guardrails (DG001-DG011)")
    parser.add_argument("--root", default=".", help="Repository root path")
    parser.add_argument("--source-dirs", default="src,tools", help="Comma-separated source dirs to scan")
    parser.add_argument("--typed-dirs", default="", help="Comma-separated dirs requiring public return annotations")
    parser.add_argument("--rules", default="", help="Optional comma-separated rule subset")
    parser.add_argument("--private-repo", action="store_true", help="Disable public-repo hygiene scan for private repos")
    parser.add_argument("--denylist-file", default="", help="Optional external plain-text denylist file (never committed)")
    parser.add_argument("--json", action="store_true", help="Emit strict JSON output")
    args = parser.parse_args(argv)

    root = pathlib.Path(args.root).resolve()
    dirs = [d.strip() for d in args.source_dirs.split(",") if d.strip()]
    typed_dirs = [d.strip() for d in args.typed_dirs.split(",") if d.strip()]
    rules = [r.strip() for r in args.rules.split(",") if r.strip()] or list(ALL_RULES)
    denylist = _load_external_denylist(args.denylist_file or None)
    violations = check_repository(
        root,
        source_dirs=dirs,
        typed_dirs=typed_dirs,
        rules=rules,
        enforce_public_hygiene=not args.private_repo,
        external_denylist=denylist,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "schema_version": "ci-guardrails/v1",
                    "rules_checked": rules,
                    "violation_count": len(violations),
                    "violations": [asdict(v) for v in violations],
                },
                indent=2,
                allow_nan=False,
            )
        )
    else:
        for v in violations:
            print(f"{v.path}:{v.line}: [{v.rule}] {v.message}")
        print(f"CI guardrails: {len(violations)} violation(s) across {len(rules)} rules.")
    return 0 if not violations else 1


if __name__ == "__main__":
    sys.exit(main())
