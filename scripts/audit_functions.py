#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit function definitions and references in the Augur QSPR codebase."""

from __future__ import annotations

import argparse
import ast
import builtins
import csv
from collections import defaultdict
from pathlib import Path


DEFAULT_ROOTS = ("qspr_app.py", "modules", "tests")
USER_ENTRY_FILES = {"qspr_app.py"}
REPORT_HINTS = ("report", "excel", "download", "generate_full_report")
IGNORED_NAME_PARTS = (" 2106", "++", "-.py")


def iter_python_files(root: Path, roots: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    for item in roots:
        path = root / item
        if path.is_file() and path.suffix == ".py":
            files.append(path)
        elif path.is_dir():
            files.extend(sorted(path.rglob("*.py")))
    files = [
        path for path in files
        if not any(part in path.name for part in IGNORED_NAME_PARTS)
    ]
    return sorted({path.resolve() for path in files})


def parse_file(path: Path) -> ast.AST | None:
    try:
        return ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return None


def call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def module_name_for_path(root: Path, path: Path) -> str:
    """Return the importable module name for a project Python file."""
    relative = path.relative_to(root).with_suffix("")
    parts = relative.parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def top_level_exports(tree: ast.AST) -> set[str]:
    """Return names that can be imported from a module without execution."""
    exports: set[str] = set()
    for node in getattr(tree, "body", []):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            exports.add(node.name)
        elif isinstance(node, ast.Assign):
            exports.update(
                target.id
                for target in node.targets
                if isinstance(target, ast.Name)
            )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            exports.add(node.target.id)
    return exports


def audit_functions(
    root: Path,
    roots: tuple[str, ...],
) -> tuple[list[dict[str, str]], dict[str, list[str]], list[str]]:
    files = iter_python_files(root, roots)
    definitions: dict[str, list[str]] = defaultdict(list)
    imports: dict[str, list[str]] = defaultdict(list)
    calls: dict[str, list[str]] = defaultdict(list)
    ui_refs: dict[str, list[str]] = defaultdict(list)
    report_refs: dict[str, list[str]] = defaultdict(list)
    parsed_files: dict[Path, ast.AST] = {}
    module_definitions: dict[str, set[str]] = {}

    for path in files:
        tree = parse_file(path)
        if tree is None:
            continue
        parsed_files[path] = tree
        rel = path.relative_to(root.resolve()).as_posix()
        module_name = module_name_for_path(root.resolve(), path)
        module_definitions[module_name] = top_level_exports(tree)

        for node in getattr(tree, "body", []):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                definitions[node.name].append(f"{rel}:{node.lineno}")

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    imports[alias.asname or alias.name].append(f"{rel}:{node.lineno}")

            elif isinstance(node, ast.Import):
                for alias in node.names:
                    imports[alias.asname or alias.name.split(".")[-1]].append(f"{rel}:{node.lineno}")

            elif isinstance(node, ast.Call):
                name = call_name(node.func)
                if name:
                    calls[name].append(f"{rel}:{node.lineno}")
                    if rel in USER_ENTRY_FILES or rel.endswith("_ui.py"):
                        ui_refs[name].append(f"{rel}:{node.lineno}")
                    if any(hint in rel.lower() or hint in name.lower() for hint in REPORT_HINTS):
                        report_refs[name].append(f"{rel}:{node.lineno}")

    unresolved_calls = find_unresolved_internal_calls(
        root.resolve(),
        parsed_files,
        module_definitions,
    )

    rows: list[dict[str, str]] = []
    duplicates: dict[str, list[str]] = {}
    for name, locations in sorted(definitions.items()):
        files_for_name = [
            location.rsplit(":", 1)[0]
            for location in locations
        ]
        if len(files_for_name) != len(set(files_for_name)):
            duplicates[name] = locations
        used = bool(calls.get(name) or imports.get(name))
        accessible = bool(ui_refs.get(name))
        in_report = bool(report_refs.get(name))
        if accessible or in_report:
            decision = "keep"
        elif used:
            decision = "review_internal"
        else:
            decision = "remove_candidate"
        rows.append(
            {
                "function": name,
                "defined_at": "; ".join(locations),
                "used": "yes" if used else "no",
                "called_at": "; ".join(calls.get(name, [])) or "-",
                "imported_at": "; ".join(imports.get(name, [])) or "-",
                "user_accessible": "yes" if accessible else "no",
                "report_path": "yes" if in_report else "no",
                "decision": decision,
            }
        )
    return rows, duplicates, unresolved_calls


def find_unresolved_internal_calls(
    root: Path,
    parsed_files: dict[Path, ast.AST],
    module_definitions: dict[str, set[str]],
) -> list[str]:
    """Find direct calls that cannot resolve to a local/imported callable.

    The check is intentionally conservative: it reports only names that are
    neither declared in the file nor available from Python builtins, and calls
    through imports of project modules whose target is absent. Dynamic imports
    and third-party module attributes are outside this static check.
    """
    internal_modules = set(module_definitions)
    unresolved: list[str] = []

    for path, tree in parsed_files.items():
        rel = path.relative_to(root).as_posix()
        has_context_injection = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "update"
            and isinstance(node.func.value, ast.Call)
            and isinstance(node.func.value.func, ast.Name)
            and node.func.value.func.id == "globals"
            for node in ast.walk(tree)
        )
        local_names = {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        }
        local_names.update(
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.arg):
                local_names.add(node.arg)

        imported_names: set[str] = set()
        module_aliases: dict[str, str] = {}
        imported_symbols: dict[str, tuple[str, str]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_names.add(alias.asname or alias.name.split(".")[0])
                    if alias.name in internal_modules:
                        module_aliases[alias.asname or alias.name] = alias.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                for alias in node.names:
                    imported_names.add(alias.asname or alias.name)
                    imported_module = node.module
                    if imported_module in internal_modules and alias.name == "*":
                        continue
                    submodule_name = f"{imported_module}.{alias.name}"
                    if submodule_name in internal_modules:
                        module_aliases[alias.asname or alias.name] = submodule_name
                        continue
                    if imported_module in internal_modules:
                        module_aliases[alias.asname or alias.name] = imported_module
                        imported_symbols[alias.asname or alias.name] = (imported_module, alias.name)

        available_names = local_names | imported_names | set(dir(builtins))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if (
                isinstance(node.func, ast.Name)
                and node.func.id not in available_names
                and not has_context_injection
            ):
                unresolved.append(f"{rel}:{node.lineno}: {node.func.id} (name not available)")
            elif isinstance(node.func, ast.Name) and node.func.id in imported_symbols:
                module_name, symbol_name = imported_symbols[node.func.id]
                if symbol_name not in module_definitions[module_name]:
                    unresolved.append(
                        f"{rel}:{node.lineno}: {module_name}.{symbol_name} (imported member not exported)"
                    )
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in module_aliases
            ):
                module_name = module_aliases[node.func.value.id]
                if node.func.attr not in module_definitions[module_name]:
                    unresolved.append(
                        f"{rel}:{node.lineno}: {module_name}.{node.func.attr} (member not exported)"
                    )
    return sorted(set(unresolved))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", default="")
    parser.add_argument("--fail-on-duplicates", action="store_true")
    parser.add_argument("--fail-on-unresolved", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    rows, duplicates, unresolved_calls = audit_functions(root, DEFAULT_ROOTS)

    fieldnames = [
        "function",
        "defined_at",
        "used",
        "called_at",
        "imported_at",
        "user_accessible",
        "report_path",
        "decision",
    ]

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        writer = csv.DictWriter(__import__("sys").stdout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if duplicates:
        print("Duplicate function definitions:")
        for name, locations in duplicates.items():
            print(f"{name}: {'; '.join(locations)}")
    else:
        print("Duplicate function definitions: none")

    if unresolved_calls:
        print("Unresolved internal calls:")
        for item in unresolved_calls:
            print(item)
    else:
        print("Unresolved internal calls: none")

    return 1 if (
        (duplicates and args.fail_on_duplicates)
        or (unresolved_calls and args.fail_on_unresolved)
    ) else 0


if __name__ == "__main__":
    raise SystemExit(main())
