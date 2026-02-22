import json, sys
p = r"e:\Materials\Materials_LLM\MatBERT_mat_prediction.ipynb"
nb = json.load(open(p, 'r', encoding='utf-8'))
cell_idx = 14  # 1-based as reported
cell = nb['cells'][cell_idx-1]
print('Cell type:', cell.get('cell_type'))
src = cell.get('source', [])
for i,line in enumerate(src, start=1):
    print(f'{i:03d}: {repr(line)}')
print('\nJoined source with visible newlines:')
joined = ''.join(src)
for i,ln in enumerate(joined.splitlines(), start=1):
    print(f'{i:03d}: {repr(ln)}')
