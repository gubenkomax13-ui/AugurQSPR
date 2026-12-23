from pathlib import Path
import ast,csv
d=Path(__file__).parent
with (d/'map.csv').open('w',newline='',encoding='utf8') as f:
 w=csv.writer(f);w.writerow(['file','line','kind','name'])
 for p in [Path('qspr_app.py'),*sorted(Path('modules').glob('*.py'))]:
  for n in ast.walk(ast.parse(p.read_text(encoding='utf-8-sig'))):
   if isinstance(n,(ast.FunctionDef,ast.ClassDef)):w.writerow([p,n.lineno,type(n).__name__,n.name])
   if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('button','radio','selectbox','file_uploader','download_button','checkbox','multiselect','text_input','text_area','number_input','slider'):
    w.writerow([p,n.lineno,n.func.attr,ast.unparse(n.args[0])[:110] if n.args else ''])
