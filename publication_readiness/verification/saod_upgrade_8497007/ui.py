from pathlib import Path
import tempfile, shutil, os
import pandas as pd
from streamlit.testing.v1 import AppTest

root=Path.cwd()
df=pd.read_csv('publication_readiness/benchmark_rc1/inputs/FreeSolv.csv').sample(200,random_state=42)
with tempfile.TemporaryDirectory() as tmp:
    for folder in ('assets','locales','help'):
        shutil.copytree(root/folder,Path(tmp)/folder)
    for file in ('descriptor_lists.json','descriptor_meanings.json','model_encyclopedia.json'):
        shutil.copy2(root/file,tmp)
    df[['smiles','expt']].to_excel(Path(tmp)/'test.xlsx',index=False)
    os.chdir(tmp)
    try:
        app=str(root/'qspr_app.py')
        src=f"""import io, streamlit as st
class Upload(io.BytesIO):
    name='test.xlsx'
    size=len(open(name,'rb').read())
st.file_uploader=lambda *a,**kw: Upload(open('test.xlsx','rb').read())
exec(compile(open({app!r},encoding='utf-8-sig').read(),{app!r},'exec'))
"""
        a=AppTest.from_string(src,default_timeout=120).run()
        next(b for b in a.button if 'Применить QC' in b.label).click().run()
        a.selectbox(key='saod2_property_col').select('expt').run()
        a.button(key='run_saod2').click().run()
        assert not a.exception, a.exception
        a.checkbox(key='saod_analogs').check().run()
        assert not a.exception, a.exception
        a.radio(key='saod_analogs_mode').set_value('Разные группы').run()
        assert not a.exception, a.exception
        box=a.selectbox(key='saod_analogs_change')
        print('choices',len(box.options))
        box.select('*C → *O').run()
        assert not a.exception, a.exception
        def pairs():
            return next(x.value for x in a.dataframe if 'Δ (B − A)' in x.value)
        view=pairs()
        print('pairs',len(view))
        assert len(view)>0 and view['Замена A → B'].eq('*C → *O').all()
        s=view.iloc[0]['SMILES A']
        a.selectbox(key='saod_analogs_item').select(s).run()
        assert not a.exception, a.exception
        view=pairs()
        assert len(view) and (view['SMILES A'].eq(s)|view['SMILES B'].eq(s)).all()
        print('filtered',len(view),'PASS')
    finally:
        os.chdir(root)
