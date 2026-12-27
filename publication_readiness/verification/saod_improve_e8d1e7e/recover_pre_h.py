"""Reconstruct and verify intermediate pre-H sources against their logged hashes."""
from pathlib import Path
import hashlib,re,subprocess
P=Path(__file__).resolve().parent;R=P.parents[2];out=P/'pre_h'/'source';out.mkdir(exist_ok=True)
log=(P/'pre_h'/'structural_first.log').read_text(encoding='utf8')
expected=dict(re.findall(r'SHA256 (\S+) ([0-9a-f]{64})',log))
core=(R/'modules/saod2_core.py').read_text(encoding='utf8')
before='    from .saod_analogs import labels as structural_labels\n    rows = []\n';assert core.count(before)==1
core=core.replace(before,'    rows = []\n')
line='        base["structural_class_labels"] = structural_labels(mol) if mol is not None else ""\n';assert core.count(line)==1
core=core.replace(line,'        from .saod_analogs import labels as structural_labels\n'+line)
analog=(R/'modules/saod_analogs.py').read_text(encoding='utf8')
start=analog.index('def hydrogen_capped_parent(core):');end=analog.index('ORDER_CHANGE = ',start);analog=analog[:start]+analog[end:]
start=analog.index("        # Reuse the map's observed H-parent rule;");end=analog.index('        # Union of each structure',start);analog=analog[:start]+analog[end:]
groups=subprocess.check_output(['git','show','e8d1e7e:modules/saod_groups.py']).decode('utf8')
for name,text in [('saod2_core.py',core),('saod_analogs.py',analog),('saod_groups.py',groups)]:
 for mode in ('lf','crlf'):
  blob=(text if mode=='lf' else text.replace('\n','\r\n')).encode('utf8');h=hashlib.sha256(blob).hexdigest()
  if h==expected[name]:
   (out/name).write_bytes(blob);print('verified',name,h,mode);break
 else:print('NOT RECONSTRUCTED',name,'expected',expected[name])

protocol=(P/'PROTOCOL.md').read_bytes().split(b'\n## Supplement after initial map')[0]
old_rules=(P.parent/'saod_esol_wide_2c003bd'/'RULES.md').read_bytes()
line=('`nВерсия 3.9: добавлены общие многозначные метки тиола, сульфида, дисульфида, сульфонамида, '
      'фосфорсодержащей группы и гетероароматического цикла. Подготовка, карта и аналоги используют '
      'одну функцию меток. Соседи по структуре ищутся также для веществ без конечного свойства; '
      'такие пары исключены из сводки Δ. Научные статусы и критерия подтверждения не меняются.').encode('utf8')
for name,variants in [('PROTOCOL.md',[protocol,protocol+b'\n',protocol+b'\r\n']),
                      ('RULES.md',[old_rules+line+ending for ending in (b'\n',b'\r\n')])]:
 for blob in variants:
  h=hashlib.sha256(blob).hexdigest()
  if h==expected[name]:
   (out/name).write_bytes(blob);print('verified',name,h);break
 else:print('NOT RECONSTRUCTED',name,'expected',expected[name])
