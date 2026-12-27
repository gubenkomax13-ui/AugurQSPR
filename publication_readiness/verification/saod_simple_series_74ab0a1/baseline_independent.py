import importlib.util,sys,subprocess,types
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[2]
source=subprocess.check_output(['git','show','74ab0a1:modules/saod2_core.py'],cwd=R)
package=types.ModuleType('modules');package.__path__=[str(R/'modules')];sys.modules['modules']=package
spec=importlib.util.spec_from_loader('modules.saod2_core',loader=None);module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module
exec(compile(source,'git:74ab0a1/modules/saod2_core.py','exec'),module.__dict__)
text=(P/'independent.py').read_text(encoding='utf8').replace("P/'independent_results.csv'","P/'baseline_independent_results.csv'").replace("P/'independent_details.csv'","P/'baseline_independent_details.csv'").replace('revision 74ab0a1 plus SAOD 3.8','revision 74ab0a1 SAOD 3.7')
exec(compile(text,str(P/'independent.py'),'exec'),{'__name__':'__main__','__file__':str(P/'independent.py')})
