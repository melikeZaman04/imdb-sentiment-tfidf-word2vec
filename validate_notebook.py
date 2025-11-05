#!/usr/bin/env python3
"""validate_notebook.py

Checks each code cell in a Jupyter notebook by attempting to compile its source.
Optionally can fix the first failing code cell by replacing it with the contents
of `temp_cell1.py` (use --fix).

Usage:
 python validate_notebook.py --notebook ngram_word2vec_notebook.ipynb [--fix]

"""
import argparse
import json
import sys
from pathlib import Path


def load_notebook(path: Path):
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def save_notebook(path: Path, nb):
    with path.open('w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=2)


def compile_cell(source_lines, cell_num):
    source = '\n'.join(source_lines)
    try:
        compile(source, f'In[{cell_num}]', 'exec')
        return True, None
    except SyntaxError as e:
        return False, e


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--notebook', required=True, help='Path to notebook (.ipynb)')
    p.add_argument('--fix', action='store_true', help='Replace first failing cell with temp_cell1.py content')
    args = p.parse_args()

    nb_path = Path(args.notebook)
    if not nb_path.exists():
        print('Notebook not found:', nb_path)
        sys.exit(2)

    nb = load_notebook(nb_path)
    cells = nb.get('cells', [])

    failures = []
    for i, cell in enumerate(cells, start=1):
        if cell.get('cell_type') != 'code':
            continue
        source = cell.get('source', [])
        ok, err = compile_cell(source, i)
        if not ok:
            failures.append((i, err, source[:5]))

    if not failures:
        print('No syntax errors found in any code cell.')
        return

    print(f'Found {len(failures)} failing code cell(s).')
    for cell_num, err, snippet in failures:
        print('\n---')
        print(f'Cell #{cell_num} SyntaxError: {err.msg} at line {err.lineno}')
        print('Snippet (first 5 lines):')
        for line in snippet:
            print(line)

    if args.fix:
        temp = Path('temp_cell1.py')
        if not temp.exists():
            print('\nCannot fix: temp_cell1.py not found in CWD')
            sys.exit(3)
        temp_src = temp.read_text(encoding='utf-8').splitlines()
        first_fail = failures[0][0]
        # find the cell index in the nb cells list corresponding to that cell number
        code_cell_indices = [i for i, c in enumerate(cells) if c.get('cell_type') == 'code']
        idx_in_list = code_cell_indices[first_fail - 1]
        print(f'\nReplacing cell #{first_fail} (index {idx_in_list}) with temp_cell1.py content')
        nb['cells'][idx_in_list]['source'] = temp_src
        save_notebook(nb_path, nb)
        print('Notebook updated. Re-run validator to confirm.')


if __name__ == '__main__':
    main()
