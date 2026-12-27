from pathlib import Path
import pandas as pd
import streamlit as st
from modules.saod_analog_ui import show

P=Path(__file__).resolve().parent
st.title('Проверка панели SAOD на полном ESOL')
processed=pd.read_csv(P/'full_processed.csv')
suspicion=pd.read_csv(P/'full_suspicion.csv')
show({'status':'success','algorithm_version':'3.9','processed':processed,'suspicion':suspicion},'browsercheck')
