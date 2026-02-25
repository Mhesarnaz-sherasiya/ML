import pandas as pd
from io import StringIO
csv_data='''a,b,c,d
1,2,3,4
5,6,8
9,10,11,'''
df=pd.read_csv(StringIO(csv_data))
print("dataframe print")
print(df)
print("dataframe columns with null sum")
print(df.isnull().sum())

csv_data='''a,b,c,d
1,2,3,4
5,6,8,
10,11,12'''
df=pd.read_csv(StringIO(csv_data))
print(df)
print(df.isnull().sum())
print(df.values)
df.dropna()
print(df)
print(df.dropna(axis=1))
df.dropna(how='all') #only drop rows where all columns are NaN
print(df)
print(df.dropna(thresh=4))  #drop rows that have not at least 4 Nan values
df.dropna(subset=['c']) #only drop column where NaN appear in specific column      

