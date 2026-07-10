import json

nb_path = r'c:\Users\vaish\OneDrive\Desktop\IDP\Modelling_IDP.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

cells = nb['cells']

keywords = ['x_scaler_steady', 'steady_model', 'input_cols_steady', 'feature_cols',
            'x_c', 'surface_flag', 'StandardScaler', 'steady', 'surface_map']

for i in range(0, 50):
    cell = cells[i]
    src = ''.join(cell.get('source', []))
    ctype = cell['cell_type']
    if any(kw in src for kw in keywords) and 'GRU' not in src:
        print(f'====== CELL [{i}] {ctype} ======')
        print(src)
        print()
