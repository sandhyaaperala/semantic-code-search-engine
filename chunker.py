
import ast


def extract_functions_from_source(source):
    """Extract functions from Python source code."""

    tree = ast.parse(source)
    results = []

    for node in ast.walk(tree):

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):

            results.append({
                "name": node.name,
                "doc": ast.get_docstring(node) or "No docstring",
                "line": node.lineno,
                "code": ast.get_source_segment(source, node)
            })

    return results


def extract_functions(filepath):
    """Extract functions from a Python file."""

    with open(filepath, "r", encoding="utf-8") as f:
        source = f.read()

    return extract_functions_from_source(source)
