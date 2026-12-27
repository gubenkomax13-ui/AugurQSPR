from pathlib import Path
import hashlib
P=Path(__file__).resolve().parent
names=['results','details','broad_0_results','broad_0_details','broad_1_results','broad_1_details','broad_2_results','broad_2_details','broad_3_results','broad_3_details','broad_robust_results','hypothesis_results','interior_results','external_results','external_details','short_hypothesis_results','short_case_hypothesis','broad_new_flags','interior_new_flags']
for n in names:
 a=hashlib.sha256((P/(n+'.csv')).read_bytes()).hexdigest();b=hashlib.sha256((P/(n+'_first.csv')).read_bytes()).hexdigest();print(n,a,b,a==b);assert a==b,n
print('PASS')
