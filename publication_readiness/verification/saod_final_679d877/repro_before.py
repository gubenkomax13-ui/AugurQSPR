import subprocess
import pandas as pd
source=subprocess.check_output(['git','show','679d877:modules/saod_endpoint_diagnostic.py'],text=True,encoding='utf8')
namespace={};exec(compile(source,'historical_saod_endpoint_diagnostic.py','exec'),namespace)
frame=pd.DataFrame({'series_id':['s']*5,'record_ids':[f'r{i}' for i in range(5)],'series_coordinate':range(5),
                    'property_value':range(5),'loo_expected_from_own_series':range(5),'loo_training_scale':[1.]*5,
                    'is_series_endpoint':['False',False,False,False,'True']})
print('historical string flags',namespace['endpoint_comparisons'](frame).record_ids.tolist())
frame.loc[0,'is_series_endpoint']=pd.NA
try:namespace['endpoint_comparisons'](frame)
except Exception as e:print('historical missing flag',type(e).__name__,str(e))
