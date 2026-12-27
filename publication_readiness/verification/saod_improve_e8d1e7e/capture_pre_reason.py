from pathlib import Path
import hashlib,re
P=Path(__file__).resolve().parent;R=P.parents[2];out=P/'pre_reason'/'source';out.mkdir(parents=True,exist_ok=True)
log=(P/'structural_final_repeat.log').read_text(encoding='utf8')
expected=dict(re.findall(r'SHA256 (\S+) ([0-9a-f]{64})',log))
core=(R/'modules/saod2_core.py').read_bytes()
old='нет структурных аналогов'.encode();new='нет подходящей опоры для численной проверки'.encode()
assert core.count(new)==1
files={'saod2_core.py':core.replace(new,old),
       'saod_analogs.py':(R/'modules/saod_analogs.py').read_bytes(),
       'saod_groups.py':(R/'modules/saod_groups.py').read_bytes()}
protocol=(P/'PROTOCOL.md').read_bytes().split(b'\n## Supplement after numerical comparison')[0]
for suffix in (b'',b'\n',b'\r\n'):
 if hashlib.sha256(protocol+suffix).hexdigest()==expected['PROTOCOL.md']:
  files['PROTOCOL.md']=protocol+suffix;break
files['RULES.md']=(P/'RULES.md').read_bytes()
assert set(files)==set(['saod2_core.py','saod_analogs.py','saod_groups.py','PROTOCOL.md','RULES.md'])
for name,blob in files.items():
 h=hashlib.sha256(blob).hexdigest();assert h==expected[name],(name,h,expected[name]);(out/name).write_bytes(blob);print('verified',name,h)
