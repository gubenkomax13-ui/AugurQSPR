"""Post-hoc diagnostic: run the fixed scenarios with an extra gain metric."""
from pathlib import Path
import sys

P = Path(__file__).resolve().parent
source = P / ('melting_run.py' if '--melting' in sys.argv else 'run.py')
script = source.read_text(encoding='utf8')
indent = ' ' if '--melting' in sys.argv else '  '
needle = indent + "for prefix in ['hypothesis','baseline']:\n"
insert = """ x=p.series_coordinate.to_numpy(float); y=p.property_value.to_numpy(float)
 errors=[]
 for k in range(len(x)):
  keep=np.arange(len(x))!=k; fit=np.polyfit(x[keep],y[keep],1)
  errors.append(abs(y[k]-np.polyval(fit,x[k])))
 floor=max(.02*float(np.ptp(y)),1e-6)
 r['gain']=(float(np.median(errors))+floor)/(float(h.cross_validation_error.min())+floor)
 r['gain_at_least_3']=bool(r['gain']>=3)
"""
assert script.count(needle)==1
insert = ''.join(indent + line[1:] if line.startswith(' ') else line for line in insert.splitlines(keepends=True))
script = script.replace(needle, insert + needle)
script = script.replace("P/'results.csv'", "P/'gain_results.csv'")
script = script.replace("P/'melting_results.csv'", "P/'melting_gain_results.csv'")
exec(compile(script, str(source), 'exec'))
