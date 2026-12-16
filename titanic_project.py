import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def get_data(url: str) -> pd.DataFrame:
    '''
    get_data: fetches data from a url and returns a pandas.DataFrame
    url: a string that hosts the path to the csv

    example usage:
    get_data('sample_data/california_housing_train.csv')
    '''
    try:
        df = pd.read_csv(url)
        return df
    except:
        print('invalid csv url/path')

    