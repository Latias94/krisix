#!/usr/bin/env python3
"""Check the published DAG, runtime dependency closures and source boundaries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CORE, SPATIAL, HTN, CROWD, COOK, ORACLE = (
    "krisix", "krisix-spatial", "krisix-htn", "krisix-crowd", "krisix-cook", "krisix-oracle"
)
SEARCH = "krisix-search"
RUNTIME = {CORE, SPATIAL, HTN, CROWD, SEARCH}
PUBLISHED = RUNTIME | {COOK}
MEMBERS = PUBLISHED | {ORACLE}
BANNED = {
    "bevy_ecs", "tokio", "serde", "serde_json", "ron", "toml", "rayon",
    "criterion", "wasm-bindgen", "web-sys", "hecs", "krisix-simd-dispatch",
}


EXPECTED_VERIM_VERSION = "0.4.2"
EXCLUDED_WORKSPACES = ("bench", "shootout", "fuzz", "sandbox")

DIRECT = {
    CORE: {"verim", "blake3"},
    SPATIAL: {CORE, "verim"},
    HTN: {CORE, "verim"},
    CROWD: {CORE, "verim"},
    SEARCH: {CORE, "verim"},
    COOK: {CORE, SPATIAL, HTN, CROWD, "serde"},
}
COOK_OPTIONAL = {SPATIAL, HTN, CROWD, "serde"}
COOK_FEATURES = {
    "default": {"std"},
    "std": {
        "alloc", "krisix/std", "krisix-spatial?/std", "krisix-htn?/std",
        "krisix-crowd?/std", "serde?/std",
    },
    "alloc": {"krisix/alloc", "krisix-spatial?/alloc", "krisix-htn?/alloc", "krisix-crowd?/alloc"},
    "serde": {"alloc", "dep:serde"},
    "spatial": {"dep:krisix-spatial"},
    "htn": {"dep:krisix-htn"},
    "crowd": {"dep:krisix-crowd"},
}
ORACLE_REF_MODULES = (
    "reference.rs", "m1_ref.rs", "m2_ref.rs", "m3_ref.rs", "flow_ref.rs", "crowd_ref.rs",
    "reachability_ref.rs", "search_ref.rs",
)
ORACLE_REF_FORBIDDEN = re.compile(
    r"\b(?:use|extern\s+crate)\s+(?:::\s*)?(?:krisix(?:_spatial|_htn|_crowd|_search|_cook)?|verim)\b|"
    r"\buse\s+\{[^}]*\b(?:krisix(?:_spatial|_htn|_crowd|_search|_cook)?|verim)\b|"
    r"\b(?:krisix(?:_spatial|_htn|_crowd|_search|_cook)?|verim)\s*::|"
    r"\bcrate\s*::\s*adapter\b"
)


def metadata(*options: str) -> dict:
    return json.loads(subprocess.check_output(
        ["cargo", "metadata", *options, "--format-version", "1"], cwd=ROOT
    ))


def check_dag(packages: list[dict]) -> list[str]:
    by_name = {p["name"]: p for p in packages}
    if by_name.keys() != MEMBERS or len(packages) != len(MEMBERS):
        return [f"expected exactly {sorted(MEMBERS)}, got {sorted(by_name)}"]
    errors = []
    edges = {}
    for name, package in by_name.items():
        if (package["publish"] == []) != (name == ORACLE):
            errors.append(f"{name}: only the oracle must have publish = false")
        deps = package["dependencies"]
        # Cargo reports the original package name even when the import is renamed.
        edges[name] = {d["name"] for d in deps} & MEMBERS
        if name not in PUBLISHED:
            missing_oracle = PUBLISHED - edges[name]
            if missing_oracle:
                errors.append(f"{name}: oracle must depend on all published crates, missing {sorted(missing_oracle)}")
            continue
        if len(deps) != len(DIRECT[name]) or {d["name"] for d in deps} != DIRECT[name]:
            errors.append(f"{name}: expected direct dependencies {sorted(DIRECT[name])}")
        for dep in deps:
            key = dep["name"]
            optional = name == COOK and key in COOK_OPTIONAL
            expected = {"blake3": {"pure"}, "serde": {"alloc", "derive"}}.get(key, set())
            if (dep["kind"] is not None or dep["target"] is not None
                    or dep["optional"] != optional or dep["uses_default_features"]
                    or set(dep["features"]) != expected):
                errors.append(f"{name}: invalid dependency kind, optionality or features for {key}")
        features = package["features"]
        if name in RUNTIME and features.get("default") != []:
            errors.append(f"{name}: runtime defaults must be empty")
        if name == COOK and {k: set(v) for k, v in features.items()} != COOK_FEATURES:
            errors.append(f"{name}: keep serde and extensions independently optional")

    def depth(node: str, path: tuple[str, ...]) -> int:
        if node in path:
            errors.append(f"cycle through {node}")
            return 3
        return max((1 + depth(dep, path + (node,)) for dep in edges[node] & PUBLISHED), default=0)

    for name in PUBLISHED:
        if depth(name, ()) > 2:
            errors.append(f"{name}: published depth exceeds two")
    return errors


def check_closure(data: dict, mode: str) -> list[str]:
    """Follow resolved normal edges on every target, excluding build and dev tools."""
    names = {p["id"]: p["name"] for p in data["packages"]}
    nodes = {n["id"]: n["deps"] for n in data["resolve"]["nodes"]}
    errors = []
    for root in data["workspace_members"]:
        if names[root] not in RUNTIME:
            continue
        seen = set()
        pending = [root]
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            seen.add(node)
            pending.extend(edge["pkg"] for edge in nodes[node] if any(
                kind["kind"] is None for kind in edge["dep_kinds"]
            ))
        packages = {names[node] for node in seen}
        forbidden = packages & (BANNED | (MEMBERS - {CORE, names[root]}))
        if forbidden or "verim" not in packages:
            errors.append(f"{names[root]} ({mode}): invalid runtime closure {sorted(packages)}")
    return errors


def check_tree(root: str, mode: str, tree: str) -> list[str]:
    """Inspect one package's resolved features and exact verim version without workspace unification."""
    errors = []
    seen = set()
    verim_versions = set()
    for row in tree.splitlines():
        package, separator, flags = row.rpartition("|")
        if not separator or not package.strip():
            raise ValueError(f"unexpected cargo tree row: {row!r}")
        parts = package.split()
        name = parts[0]
        version = parts[1].lstrip("v") if len(parts) >= 2 else ""
        seen.add(name)
        enabled = set(filter(None, flags.split(",")))
        if name == "verim":
            verim_versions.add(version)
            if version != EXPECTED_VERIM_VERSION:
                errors.append(
                    f"{root} ({mode}): expected verim {EXPECTED_VERIM_VERSION}, got {version or '<missing>'}"
                )
        if name in BANNED or name in MEMBERS - {root, CORE}:
            errors.append(f"{root} ({mode}): forbidden package {name}")
        if name in RUNTIME | {"verim", "blake3"}:
            allowed = {"pure"} if name == "blake3" else set()
            if name == root and mode == "default":
                allowed.add("default")
            if mode == "alloc only" and name in RUNTIME:
                allowed.add("alloc")
            if enabled != allowed:
                errors.append(f"{root} ({mode}): unexpected {name} features {sorted(enabled)}")
    if len(verim_versions) > 1:
        errors.append(f"{root} ({mode}): multiple verim versions resolved {sorted(verim_versions)}")
    missing = {root, CORE, "verim", "blake3"} - seen
    if missing:
        errors.append(f"{root} ({mode}): missing {sorted(missing)}")
    return errors


def check_verim_versions(data: dict, label: str) -> list[str]:
    """Ensure every workspace resolves a single exact EXPECTED_VERIM_VERSION."""
    versions = sorted({p["version"] for p in data["packages"] if p["name"] == "verim"})
    if versions != [EXPECTED_VERIM_VERSION]:
        return [f"{label}: expected single verim {EXPECTED_VERIM_VERSION}, got {versions}"]
    return []


def check_excluded_verim() -> list[str]:
    errors = []
    for ws in EXCLUDED_WORKSPACES:
        manifest = ROOT / ws / "Cargo.toml"
        if not manifest.exists():
            continue
        data = json.loads(subprocess.check_output(
            ["cargo", "metadata", "--manifest-path", str(manifest), "--locked", "--format-version", "1"],
            cwd=ROOT,
        ))
        errors.extend(check_verim_versions(data, ws))
    return errors


def isolated_trees() -> list[str]:
    errors = []
    for root in sorted(RUNTIME):
        for mode, options in [
            ("default", []),
            ("no defaults", ["--no-default-features"]),
            ("alloc only", ["--no-default-features", "--features", "alloc"]),
        ]:
            tree = subprocess.check_output([
                "cargo", "tree", "--offline", "-p", root, *options, "--edges", "normal",
                "--target", "all", "--prefix", "none", "--no-dedupe", "--format", "{p}|{f}",
            ], cwd=ROOT, text=True)
            errors.extend(check_tree(root, mode, tree))
    return errors


# Mask non-code without moving line numbers. Rust block comments may nest.
TOKEN = re.compile(r'''//[^\n]*|/\*|(?:br|cr|r)(?P<hash>\#*)"|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\\n])' ''', re.S | re.X)
CFG = re.compile(r"#\s*\[\s*cfg\s*\(([^\]]*)\)\s*\]")


def arguments(text: str) -> list[str]:
    """Split a masked list at top-level commas, stopping at its closing parenthesis."""
    parts = []
    depth = start = 0
    for i, char in enumerate(text):
        if not depth and char == ")":
            text = text[:i]
            break
        if not depth and char == ",":
            parts.append(text[start:i].strip())
            start = i + 1
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
    if text[start:].strip():
        parts.append(text[start:].strip())
    return parts


def requires_test(expr: str) -> bool:
    """Skip only predicates that imply test, even with nested all/any groups."""
    expr = expr.strip().removesuffix(",").strip()
    if expr == "test":
        return True
    group = re.fullmatch(r"(all|any)\s*\((.*)\)", expr, re.S)
    if not group:
        return False
    children = arguments(group[2])
    combine = any if group[1] == "all" else all
    return bool(children) and combine(map(requires_test, children))


def blank(text: str) -> str:
    return re.sub(r"[^\n]", " ", text)


def mask_literals(source: str) -> str:
    chunks = []
    pos = 0
    while match := TOKEN.search(source, pos):
        chunks.append(source[pos:match.start()])
        end = match.end()
        if match[0] == "/*":
            depth = 1
            for delimiter in re.finditer(r"/\*|\*/", source[end:]):
                depth += 1 if delimiter[0] == "/*" else -1
                if not depth:
                    end += delimiter.end()
                    break
            else:
                end = len(source)
        elif match["hash"] is not None:
            marker = '"' + match["hash"]
            stop = source.find(marker, end)
            end = len(source) if stop < 0 else stop + len(marker)
        chunks.append(blank(source[match.start():end]))
        pos = end
    return "".join(chunks) + source[pos:]


ITEM_STARTERS = frozenset({
    "fn", "async", "unsafe", "const", "static", "struct", "enum", "union",
    "trait", "impl", "mod", "use", "type", "extern", "macro_rules", "let",
    "return", "for", "while", "loop", "if", "match",
})


def _starts_item_or_stmt(code: str, start: int) -> bool:
    """Return True if the token sequence after #[cfg(test)] starts a Rust item/statement."""
    i = start
    n = len(code)
    # Skip whitespace and any chained `#[...]` attributes.
    while i < n:
        while i < n and code[i].isspace():
            i += 1
        if i + 1 < n and code[i] == "#" and code[i + 1] == "[":
            d = 0
            i += 1
            while i < n:
                if code[i] == "[":
                    d += 1
                elif code[i] == "]":
                    d -= 1
                    if d == 0:
                        i += 1
                        break
                i += 1
            continue
        break
    m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", code[i:])
    if not m:
        return False
    tok = m.group(1)
    if tok == "pub":
        i += len(tok)
        while i < n and code[i].isspace():
            i += 1
        # Skip optional visibility qualifier like `pub(crate)` / `pub(in ...)`.
        if i < n and code[i] == "(":
            d = 0
            while i < n:
                if code[i] == "(":
                    d += 1
                elif code[i] == ")":
                    d -= 1
                    if d == 0:
                        i += 1
                        break
                i += 1
        while i < n and code[i].isspace():
            i += 1
        m2 = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", code[i:])
        return bool(m2 and m2.group(1) in ITEM_STARTERS)
    return tok in ITEM_STARTERS


def code_only(source: str) -> str:
    code = mask_literals(source)
    # Skip #[cfg(test)] items, statements, fields, variants, match arms, or list elements
    # without ever crossing an enclosing delimiter or swallowing production code.
    pos = 0
    while match := CFG.search(code, pos):
        if not requires_test(match[1]):
            pos = match.end()
            continue
        enclosing: list[str] = []
        for ch in code[:match.start()]:
            if ch in "[{(":
                enclosing.append(ch)
            elif ch in "]})" and enclosing:
                enclosing.pop()
        in_list = bool(enclosing and enclosing[-1] in "([")
        comma_delimited = in_list or (
            bool(enclosing and enclosing[-1] == "{")
            and not _starts_item_or_stmt(code, match.end())
        )
        depth = 0
        seen_brace = False
        end_i = len(code)
        for i in range(match.end(), len(code)):
            char = code[i]
            if char in "[{(":
                depth += 1
                if char == "{":
                    seen_brace = True
            elif char in "]})":
                if depth == 0:
                    # Hit the enclosing closing delimiter (e.g. last field/arg without comma);
                    # stop before it so the enclosing scope remains intact.
                    end_i = i
                    break
                depth -= 1
                if depth == 0 and char == "}" and (not in_list) and seen_brace:
                    end_i = i + 1
                    break
            elif depth == 0:
                if comma_delimited and char == ",":
                    end_i = i + 1
                    break
                if (not comma_delimited) and char == ";":
                    end_i = i + 1
                    break
        code = code[:match.start()] + blank(code[match.start():end_i]) + code[end_i:]
        pos = end_i
    return code


MATH = (r"sin|cos|tan|sin_cos|asin|acos|atan|atan2|sinh|cosh|tanh|asinh|acosh|atanh|"
        r"exp|exp2|exp_m1|ln|ln_1p|log2|log10|log|powf|powi|cbrt|hypot|mul_add|recip")
RULES = {
    "unsafe code": r"\bunsafe\b",
    "unordered collection": r"\bHash(?:Map|Set)\b",
    "abort or forget": r"\b(?:process\s*::\s*(?:\{[^}]*\b)?abort|mem\s*::\s*(?:\{[^}]*\b)?forget)\b",
    "private escape hatch": r"\bpub\s+mod\s+__private\b",
    "raw floating-point operation": rf"(?:\.\s*|\bf(?:32|64)\s*>?\s*::\s*)(?:{MATH})\s*\(",
}


def scan(label: str, source: str, runtime: bool, root: bool = False) -> list[str]:
    code = code_only(source)
    errors = []
    if root:
        # Inner attributes must belong to the crate, not to a nested module.
        preamble = re.match(r"(?:\s*#!\s*\[[^\]]*\])*", code)[0]
        attrs = [r"forbid\s*\(\s*unsafe_code\s*\)"]
        if runtime:
            attrs.append("no_std")
        for attr in attrs:
            if not re.search(rf"#!\s*\[\s*{attr}\s*\]", preamble):
                errors.append(f"{label}: missing crate attribute {attr}")
    for reason, pattern in RULES.items():
        if not runtime and reason not in {"unsafe code", "unordered collection"}:
            continue
        for match in re.finditer(pattern, code):
            # verim takes three vector operands. Scalar mul_add takes two,
            # even with a trailing comma. Clippy also checks resolved types.
            if (match[0].startswith(".") and "mul_add" in match[0]
                    and len(arguments(code[match.end():])) == 3):
                continue
            line = code.count("\n", 0, match.start()) + 1
            errors.append(f"{label}:{line}: {reason}")
    return errors


# Detect local home paths, machine-specific scratch variables, private IPv4
# ranges, and commands that name a remote host. Report locations only.
PRIVATE = re.compile(
    r"(?i)(?:[a-z]:[\\/](?!/)|(?:~|/(?:users|home|private|var|tmp|volumes|mnt))/|"
    r"\b(?:ssh|scp|sftp)\s+(?:-\S+\s+)*[\w.@-]+|\bagent_scratch\b|"
    r"\b(?:(?:10|127)\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))"
    r"(?:\.\d{1,3}){2}\b)"
)


def check_files() -> list[str]:
    errors = []
    root_licenses = {
        lic: (ROOT / lic).read_bytes()
        for lic in ("LICENSE-MIT", "LICENSE-APACHE")
        if (ROOT / lic).is_file()
    }
    if len(root_licenses) != 2:
        errors.append("workspace root must provide both LICENSE-MIT and LICENSE-APACHE")
    for name in sorted(PUBLISHED):
        pkg_dir = ROOT / "crates" / name
        for lic, expected in root_licenses.items():
            pkg_lic = pkg_dir / lic
            if not pkg_lic.is_file() or pkg_lic.read_bytes() != expected:
                errors.append(f"{name}: missing or mismatched {lic} (required in packaged tarball)")
        src = pkg_dir / "src"
        if not (src / "lib.rs").is_file():
            errors.append(f"{name}: missing library root")
        sources = {path: path.read_text(encoding="utf-8") for path in sorted(src.parent.rglob("*.rs"))}
        for path, source in sources.items():
            # Only src carries runtime policy. Examples and build scripts also require safe Rust.
            if src not in path.parents:
                if "tests" not in path.relative_to(src.parent).parts:
                    errors.extend(scan(str(path.relative_to(ROOT)), source, False))
                continue
            # An out-of-line test module inherits its parent's cfg(test).
            parent = path.parent / "mod.rs"
            if path.parent == src:
                parent = src / "lib.rs"
            elif parent not in sources:
                parent = path.parent.with_suffix(".rs")
            if path.stem != "mod" and parent != path and parent in sources:
                declaration = rf"\bmod\s+{re.escape(path.stem)}\s*;"
                if (re.search(declaration, mask_literals(sources[parent]))
                        and not re.search(declaration, code_only(sources[parent]))):
                    continue
            errors.extend(scan(str(path.relative_to(ROOT)), source, name in RUNTIME,
                               path == src / "lib.rs"))
    oracle_src = ROOT / "crates" / ORACLE / "src"
    for ref_name in ORACLE_REF_MODULES:
        ref_path = oracle_src / ref_name
        if not ref_path.is_file():
            errors.append(f"{ORACLE}: missing reference module {ref_name}")
            continue
        ref_code = code_only(ref_path.read_text(encoding="utf-8"))
        for match in ORACLE_REF_FORBIDDEN.finditer(ref_code):
            line = ref_code.count("\n", 0, match.start()) + 1
            errors.append(f"{ref_path.relative_to(ROOT)}:{line}: reference oracle must stay independent of production crates")
    agents = ROOT / "AGENTS.md"
    if not agents.exists() or len(agents.read_text(encoding="utf-8").splitlines()) > 150:
        errors.append("AGENTS.md must exist and fit within 150 lines")
    scan_exts = {".md", ".mdx", ".rst", ".txt", ".rs", ".toml", ".yml", ".yaml", ".py", ".html"}
    for path in ROOT.rglob("*"):
        if path.suffix.lower() not in scan_exts or not path.is_file():
            continue
        if any(part in {".git", "target"} for part in path.parts):
            continue
        if path == Path(__file__).resolve():
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if PRIVATE.search(line):
                errors.append(f"{path.relative_to(ROOT)}:{number}: private host or path")
    return errors


def self_test() -> None:
    clean = '''#![no_std]
    #![forbid(unsafe_code)]
    /* unsafe /* nested */ x.sin() */ // HashSet
    const A: &str = r##"unsafe } /*"##;
    #[cfg(test)] mod tests { fn test() { unsafe {} } }
    #[cfg(all(feature = "alloc", test))] fn test() { x.sin(); }
    #[cfg(test)] mod test_file;
    #[cfg(all(test, any(unix, windows)))] fn nested() { x.mul_add(y, z); }
    #[cfg(all(any(feature = "alloc", feature = "std"), test))] mod nested_file;
    fn normal() { verim::math::sin(x); }
    fn vector<S: verim::simd::Simd>(s: S) { s.mul_add(x, s.add(y, z), w); }
    fn vector_tail() { simd.mul_add(x, y, z,); }
    '''
    assert not scan("clean", clean, True, True)
    for bad in ["unsafe {}", "x.\nsin\n()", "#[cfg(not(test))] f32::recip(x)",
                "#[cfg(any(test, unix))] f64::mul_add(a,b,c)", "HashMap", "HashSet",
                "x.mul_add(y, z,)", "x.mul_add(f(a, b), z)", "simd.mul_add(x, y)",
                "simd.mul_add(x.sin(), y, z)", "<f64>::powi(x, 2)",
                "#[cfg(all(any(test, unix), windows))] fn f() { x.sin() }",
                "#[cfg(all(test, any(unix, windows)))] mod t; x.recip()",
                "mem /*x*/ ::forget(x)", "process::abort()", "pub mod __private {}",
                "#[cfg(test)] mod t {} unsafe {}", "#[cfg(test)] mod t; x.hypot(y)",
                "fn prod(#[cfg(test)] _dbg: bool) { core::mem::forget(1); }"]:
        assert scan("bad", bad, True), bad
    assert scan("cook", "unsafe fn x() {}", False)
    assert scan("cook", "use std::collections::HashMap;", False)
    assert scan("cook", "use std::collections::HashSet;", False)
    assert scan("field", "pub struct S { #[cfg(test)] dbg: u32, pub bad: HashMap<u32, u32>, } pub fn prod() { unsafe { core::mem::forget(1); } }", True)
    assert scan("pub_field", "pub struct S { #[cfg(test)] pub dbg: u32, pub bad: HashMap<u32, u32>, }", True)
    assert scan("last_field", "pub struct S { #[cfg(test)] dbg: u32 } pub fn prod() { unsafe {} }", True)
    assert scan("variant", "pub enum E { #[cfg(test)] TestOnly, Real(HashMap<u32, u32>), } pub fn prod() { let _ = 1.0_f32.sin(); }", True)
    assert scan("match_arm", "pub fn f(x: u32) -> u32 { match x { #[cfg(test)] 0 => 1, _ => { unsafe { 0 } } } }", True)
    assert scan("array_el", "const A: &[u32] = &[#[cfg(test)] 1, 2]; pub fn prod() { unsafe {} }", True)
    assert not scan("generic_test_fn", "#[cfg(test)] pub fn helper<A, B>(x: A, y: B) { unsafe {} }", True)
    assert "pub mod prod_mod;" in code_only("pub struct S { #[cfg(test)] dbg: u32, ok: u32, } pub mod prod_mod; pub fn h() { let _ = 1; }")
    assert len(scan("attrs", "// #![no_std]", True, True)) == 2
    assert scan("nested", "mod inner { #![no_std] #![forbid(unsafe_code)] }", True, True)
    assert PRIVATE.search("ssh" + " example")
    assert PRIVATE.search(".".join(("192", "168", "0", "1")))
    assert not PRIVATE.search("Release 10.2.1")
    assert not PRIVATE.search("https://example.org/docs/adr/0001.md")
    fixture = {"packages": [{"id": n, "name": n} for n in (CORE, "verim", "serde")],
               "workspace_members": [CORE], "resolve": {"nodes": [
                   {"id": CORE, "deps": [{"pkg": "verim", "dep_kinds": [{"kind": None}]}]},
                   {"id": "verim", "deps": [{"pkg": "serde", "dep_kinds": [{"kind": "dev"}]}]},
                   {"id": "serde", "deps": []}]}}
    assert not check_closure(fixture, "test")
    fixture["resolve"]["nodes"][1]["deps"][0]["dep_kinds"][0]["kind"] = None
    assert check_closure(fixture, "test")
    # The oracle's std-enabled cook dependency must not taint isolated runtime features.
    tree = f"krisix-htn v0.1|default\nkrisix v0.1|\nverim v{EXPECTED_VERIM_VERSION}|\nblake3 v1.8|pure"
    assert not check_tree(HTN, "default", tree)
    assert not check_tree(HTN, "no defaults", tree.replace("|default", "|"))
    assert not check_tree(
        HTN, "alloc only", f"krisix-htn v0.1|alloc\nkrisix v0.1|alloc\nverim v{EXPECTED_VERIM_VERSION}|\nblake3 v1.8|pure"
    )
    assert check_tree(
        HTN, "alloc only", f"krisix-htn v0.1|alloc\nkrisix v0.1|alloc\nverim v{EXPECTED_VERIM_VERSION}|std\nblake3 v1.8|pure"
    )
    assert check_tree(HTN, "no defaults", tree)
    assert check_tree(HTN, "default", tree.replace("krisix v0.1|", "krisix v0.1|std"))
    # Mutation checks: wrong verim version and duplicate verim versions must fail.
    assert check_tree(HTN, "default", tree.replace(f"verim v{EXPECTED_VERIM_VERSION}|", "verim v0.3.0|"))
    assert check_tree(HTN, "default", tree + "\nverim v0.3.0|")
    assert not check_verim_versions({"packages": [{"name": "verim", "version": EXPECTED_VERIM_VERSION}]}, "ok")
    assert check_verim_versions({"packages": [{"name": "verim", "version": "0.3.0"}]}, "wrong")
    assert check_verim_versions(
        {"packages": [{"name": "verim", "version": "0.3.0"}, {"name": "verim", "version": EXPECTED_VERIM_VERSION}]},
        "dup",
    )
    assert ORACLE_REF_FORBIDDEN.search("use krisix_search::SearchScore;")
    assert ORACLE_REF_FORBIDDEN.search("use {krisix_search as search};")
    assert ORACLE_REF_FORBIDDEN.search("let x = krisix_search::SearchScore::ZERO;")
    assert ORACLE_REF_FORBIDDEN.search("use krisix_crowd::CrowdWorld;")
    assert ORACLE_REF_FORBIDDEN.search("use {krisix::tick::Tick};")
    assert ORACLE_REF_FORBIDDEN.search("use crate::adapter::to_ref_brain;")
    assert not ORACLE_REF_FORBIDDEN.search("use std::collections::BTreeMap;")
    for leak in [f"verim v{EXPECTED_VERIM_VERSION}|std", "blake3 v1.8|pure,std", "krisix v0.1|alloc,std",
                 "krisix-htn v0.1|default,std", "hecs v1|", "krisix-simd-dispatch v1|",
                 "serde v1|", "bevy_ecs v1|", "krisix-spatial v0.1|", "krisix-crowd v0.1|",
                 "krisix-search v0.2|"]:
        assert check_tree(HTN, "default", tree + "\n" + leak), leak
    packages = metadata("--no-deps")["packages"]
    assert not check_dag(packages)
    by_name = {p["name"]: p for p in packages}
    by_name[COOK]["features"]["std"].append("serde")
    assert check_dag(packages)
    by_name[COOK]["features"]["std"].pop()
    verim = next(d for d in by_name[CORE]["dependencies"] if d["name"] == "verim")
    verim["features"].append("std")
    assert check_dag(packages)
    verim["features"].pop()
    for root in sorted(PUBLISHED):
        deps = by_name[root]["dependencies"]
        for name in ("hecs", "krisix-simd-dispatch", "extra"):
            deps.append(dict(deps[0], name=name, rename="alias"))
            assert check_dag(packages), (root, name)
            deps.pop()
    for root, name in [(CORE, "verim"), (HTN, CORE), (SEARCH, CORE), (COOK, "serde")]:
        dep = next(d for d in by_name[root]["dependencies"] if d["name"] == name)
        dep["optional"] = not dep["optional"]
        assert check_dag(packages)
        dep["optional"] = not dep["optional"]
    for root in (HTN, SEARCH):
        deps = by_name[root]["dependencies"]
        deps.append(dict(deps[0], name=SPATIAL))
        assert check_dag(packages)
        deps.pop()
    by_name[COOK]["dependencies"].append(dict(by_name[COOK]["dependencies"][0], name=ORACLE))
    assert check_dag(packages)
    by_name[COOK]["dependencies"].pop()
    by_name[ORACLE]["publish"] = None
    assert check_dag(packages)
    print("Boundary self-tests passed.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
        return 0
    errors = check_dag(metadata("--no-deps")["packages"])
    default_meta = metadata()
    errors.extend(check_closure(default_meta, "default"))
    errors.extend(check_verim_versions(default_meta, "workspace"))
    errors.extend(check_closure(metadata("--no-default-features"), "no defaults"))
    errors.extend(check_excluded_verim())
    errors.extend(isolated_trees())
    errors.extend(check_files())
    if errors:
        print("\n".join(sorted(errors)), file=sys.stderr)
        return 1
    print("Workspace, runtime dependencies, source hygiene and public docs passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
