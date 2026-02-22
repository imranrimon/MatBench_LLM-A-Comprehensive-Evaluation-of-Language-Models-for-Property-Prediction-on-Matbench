import sys, json, ast
from pathlib import Path

def check_notebook(nb_path):
    p = Path(nb_path)
    if not p.exists():
        print(f"ERROR: {nb_path} not found")
        return 2
    nb = json.loads(p.read_text(encoding='utf-8'))
    errors = []
    for i, cell in enumerate(nb.get('cells', []), start=1):
        if cell.get('cell_type') != 'code':
            continue
        source = ''.join(cell.get('source', []))
        try:
            ast.parse(source)
        except SyntaxError as e:
            errors.append((i, e))
    if not errors:
        print(f"OK: No syntax errors in code cells of {p}")
        return 0
    print(f"Found {len(errors)} syntax error(s) in {p}:")
    for cell_idx, err in errors:
        print(f"  Cell {cell_idx}: {err}")
    return 1

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: check_notebook_syntax.py path/to/notebook.ipynb')
        sys.exit(2)
    sys.exit(check_notebook(sys.argv[1]))
