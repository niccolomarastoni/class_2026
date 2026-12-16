import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from local_functions.functions import get_data

st.title('Titanic Project')

url = 'https://raw.githubusercontent.com/datasciencedojo/datasets/refs/heads/master/titanic.csv'
titanic_df = get_data(url)

titanic_df_bkp = titanic_df.copy()
titanic_df = titanic_df.drop(['Cabin'], axis=1)


st.sidebar.write('sidebar')

if st.sidebar.toggle('show df'):
    st.write(titanic_df)


