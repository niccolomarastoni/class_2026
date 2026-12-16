import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from local_functions.functions import get_data

url = 'https://raw.githubusercontent.com/datasciencedojo/datasets/refs/heads/master/titanic.csv'
titanic_df = get_data(url)
print(titanic_df.head())

titanic_df_bkp = titanic_df.copy()
titanic_df = titanic_df.drop(['Cabin'], axis=1)
titanic_df.info()
print(titanic_df.describe().T)