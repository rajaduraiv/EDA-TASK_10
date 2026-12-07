# EDA-TASK_10

# EDA Task 10 – Exploratory Data Analysis

## Overview
This README documents the EDA Task 10 notebook. It includes the notebook code cells and their saved outputs, including text results and any charts.

## Notebook Code and Outputs

The following code and outputs are taken directly from the uploaded notebook. Notebook markdown explanations are preserved.


### Code Cell 1

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings('ignore')
```

**Output:** No saved output for this cell.


### Code Cell 2

```python
df = pd.read_csv("/content/kc_house_data.csv")
```

**Output:** No saved output for this cell.


### Code Cell 3

```python
print("First 5 Records:")
display(df.head())

print("Last 5 Records:")
display(df.tail())

print("Dataset Shape:", df.shape)

print("Column Names:")
print(df.columns)

df.info()
```

**Output**

```text
First 5 Records:

           id             date     price  bedrooms  bathrooms  sqft_living  \
0  7129300520  20141013T000000  221900.0         3       1.00         1180   
1  6414100192  20141209T000000  538000.0         3       2.25         2570   
2  5631500400  20150225T000000  180000.0         2       1.00          770   
3  2487200875  20141209T000000  604000.0         4       3.00         1960   
4  1954400510  20150218T000000  510000.0         3       2.00         1680   

   sqft_lot  floors  waterfront  view  ...  grade  sqft_above  sqft_basement  \
0      5650     1.0           0     0  ...      7        1180              0   
1      7242     2.0           0     0  ...      7        2170            400   
2     10000     1.0           0     0  ...      6         770              0   
3      5000     1.0           0     0  ...      7        1050            910   
4      8080     1.0           0     0  ...      8        1680              0   

   yr_built  yr_renovated  zipcode      lat     long  sqft_living15  \
0      1955             0    98178  47.5112 -122.257           1340   
1      1951          1991    98125  47.7210 -122.319           1690   
2      1933             0    98028  47.7379 -122.233           2720   
3      1965             0    98136  47.5208 -122.393           1360   
4      1987             0    98074  47.6168 -122.045           1800   

   sqft_lot15  
0        5650  
1        7639  
2        8062  
3        5000  
4        7503  

[5 rows x 21 columns]

Last 5 Records:

               id             date     price  bedrooms  bathrooms  \
21608   263000018  20140521T000000  360000.0         3       2.50   
21609  6600060120  20150223T000000  400000.0         4       2.50   
21610  1523300141  20140623T000000  402101.0         2       0.75   
21611   291310100  20150116T000000  400000.0         3       2.50   
21612  1523300157  20141015T000000  325000.0         2       0.75   

       sqft_living  sqft_lot  floors  waterfront  view  ...  grade  \
21608         1530      1131     3.0           0     0  ...      8   
21609         2310      5813     2.0           0     0  ...      8   
21610         1020      1350     2.0           0     0  ...      7   
21611         1600      2388     2.0           0     0  ...      8   
21612         1020      1076     2.0           0     0  ...      7   

       sqft_above  sqft_basement  yr_built  yr_renovated  zipcode      lat  \
21608        1530              0      2009             0    98103  47.6993   
21609        2310              0      2014             0    98146  47.5107   
21610        1020              0      2009             0    98144  47.5944   
21611        1600              0      2004             0    98027  47.5345   
21612        1020              0      2008             0    98144  47.5941   

          long  sqft_living15  sqft_lot15  
21608 -122.346           1530        1509  
21609 -122.362           1830        7200  
21610 -122.299           1020        2007  
21611 -122.069           1410        1287  
21612 -122.299           1020        1357  

[5 rows x 21 columns]

Dataset Shape: (21613, 21)
Column Names:
Index(['id', 'date', 'price', 'bedrooms', 'bathrooms', 'sqft_living',
       'sqft_lot', 'floors', 'waterfront', 'view', 'condition', 'grade',
       'sqft_above', 'sqft_basement', 'yr_built', 'yr_renovated', 'zipcode',
       'lat', 'long', 'sqft_living15', 'sqft_lot15'],
      dtype='object')
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 21613 entries, 0 to 21612
Data columns (total 21 columns):
 #   Column         Non-Null Count  Dtype  
---  ------         --------------  -----  
 0   id             21613 non-null  int64  
 1   date           21613 non-null  object 
 2   price          21613 non-null  float64
 3   bedrooms       21613 non-null  int64  
 4   bathrooms      21613 non-null  float64
 5   sqft_living    21613 non-null  int64  
 6   sqft_lot       21613 non-null  int64  
 7   floors         21613 non-null  float64
 8   waterfront     21613 non-null  int64  
 9   view           21613 non-null  int64  
 10  condition      21613 non-null  int64  
 11  grade          21613 non-null  int64  
 12  sqft_above     21613 non-null  int64  
 13  sqft_basement  21613 non-null  int64  
 14  yr_built       21613 non-null  int64  
 15  yr_renovated   21613 non-null  int64  
 16  zipcode        21613 non-null  int64  
 17  lat            21613 non-null  float64
 18  long           21613 non-null  float64
 19  sqft_living15  21613 non-null  int64  
 20  sqft_lot15     21613 non-null  int64  
dtypes: float64(5), int64(15), object(1)
memory usage: 3.5+ MB
```


### Code Cell 4

```python
print(df.dtypes)

print("Missing Values:")
print(df.isnull().sum())

print("Missing Value Percentage:")
print((df.isnull().sum() / len(df)) * 100)

display(df.describe())

print("Duplicate Records:", df.duplicated().sum())
```

**Output**

```text
id                 int64
date              object
price            float64
bedrooms           int64
bathrooms        float64
sqft_living        int64
sqft_lot           int64
floors           float64
waterfront         int64
view               int64
condition          int64
grade              int64
sqft_above         int64
sqft_basement      int64
yr_built           int64
yr_renovated       int64
zipcode            int64
lat              float64
long             float64
sqft_living15      int64
sqft_lot15         int64
dtype: object
Missing Values:
id               0
date             0
price            0
bedrooms         0
bathrooms        0
sqft_living      0
sqft_lot         0
floors           0
waterfront       0
view             0
condition        0
grade            0
sqft_above       0
sqft_basement    0
yr_built         0
yr_renovated     0
zipcode          0
lat              0
long             0
sqft_living15    0
sqft_lot15       0
dtype: int64
Missing Value Percentage:
id               0.0
date             0.0
price            0.0
bedrooms         0.0
bathrooms        0.0
sqft_living      0.0
sqft_lot         0.0
floors           0.0
waterfront       0.0
view             0.0
condition        0.0
grade            0.0
sqft_above       0.0
sqft_basement    0.0
yr_built         0.0
yr_renovated     0.0
zipcode          0.0
lat              0.0
long             0.0
sqft_living15    0.0
sqft_lot15       0.0
dtype: float64

                 id         price      bedrooms     bathrooms   sqft_living  \
count  2.161300e+04  2.161300e+04  21613.000000  21613.000000  21613.000000   
mean   4.580302e+09  5.400881e+05      3.370842      2.114757   2079.899736   
std    2.876566e+09  3.671272e+05      0.930062      0.770163    918.440897   
min    1.000102e+06  7.500000e+04      0.000000      0.000000    290.000000   
25%    2.123049e+09  3.219500e+05      3.000000      1.750000   1427.000000   
50%    3.904930e+09  4.500000e+05      3.000000      2.250000   1910.000000   
75%    7.308900e+09  6.450000e+05      4.000000      2.500000   2550.000000   
max    9.900000e+09  7.700000e+06     33.000000      8.000000  13540.000000   

           sqft_lot        floors    waterfront          view     condition  \
count  2.161300e+04  21613.000000  21613.000000  21613.000000  21613.000000   
mean   1.510697e+04      1.494309      0.007542      0.234303      3.409430   
std    4.142051e+04      0.539989      0.086517      0.766318      0.650743   
min    5.200000e+02      1.000000      0.000000      0.000000      1.000000   
25%    5.040000e+03      1.000000      0.000000      0.000000      3.000000   
50%    7.618000e+03      1.500000      0.000000      0.000000      3.000000   
75%    1.068800e+04      2.000000      0.000000      0.000000      4.000000   
max    1.651359e+06      3.500000      1.000000      4.000000      5.000000   

              grade    sqft_above  sqft_basement      yr_built  yr_renovated  \
count  21613.000000  21613.000000   21613.000000  21613.000000  21613.000000   
mean       7.656873   1788.390691     291.509045   1971.005136     84.402258   
std        1.175459    828.090978     442.575043     29.373411    401.679240   
min        1.000000    290.000000       0.000000   1900.000000      0.000000   
25%        7.000000   1190.000000       0.000000   1951.000000      0.000000   
50%        7.000000   1560.000000       0.000000   1975.000000      0.000000   
75%        8.000000   2210.000000     560.000000   1997.000000      0.000000   
max       13.000000   9410.000000    4820.000000   2015.000000   2015.000000   

            zipcode           lat          long  sqft_living15     sqft_lot15  
count  21613.000000  21613.000000  21613.000000   21613.000000   21613.000000  
mean   98077.939805     47.560053   -122.213896    1986.552492   12768.455652  
std       53.505026      0.138564      0.140828     685.391304   27304.179631  
min    98001.000000     47.155900   -122.519000     399.000000     651.000000  
25%    98033.000000     47.471000   -122.328000    1490.000000    5100.000000  
50%    98065.000000     47.571800   -122.230000    1840.000000    7620.000000  
75%    98118.000000     47.678000   -122.125000    2360.000000   10083.000000  
max    98199.000000     47.777600   -121.315000    6210.000000  871200.000000

Duplicate Records: 0
```


### Code Cell 5

```python
df.dropna(how='all', inplace=True)

print(df.isnull().sum())

df['bedrooms'] = df['bedrooms'].fillna(df['bedrooms'].median())
df['bathrooms'] = df['bathrooms'].fillna(df['bathrooms'].median())

df['sqft_living'] = df['sqft_living'].fillna(df['sqft_living'].median())
df['sqft_lot'] = df['sqft_lot'].fillna(df['sqft_lot'].median())

df['floors'] = df['floors'].fillna(df['floors'].median())

df['waterfront'] = df['waterfront'].fillna(df['waterfront'].mode()[0])
df['view'] = df['view'].fillna(df['view'].mode()[0])

df['price'] = df['price'].fillna(df['price'].median())
```

**Output**

```text
id               0
date             0
price            0
bedrooms         0
bathrooms        0
sqft_living      0
sqft_lot         0
floors           0
waterfront       0
view             0
condition        0
grade            0
sqft_above       0
sqft_basement    0
yr_built         0
yr_renovated     0
zipcode          0
lat              0
long             0
sqft_living15    0
sqft_lot15       0
dtype: int64
```


### Code Cell 6

```python
print("Zero Bedrooms:", (df['bedrooms'] == 0).sum())
print("Zero Bathrooms:", (df['bathrooms'] == 0).sum())

df.loc[df['bedrooms'] == 0, 'bedrooms'] = np.nan
df.loc[df['bathrooms'] == 0, 'bathrooms'] = np.nan

df['bedrooms'] = df['bedrooms'].fillna(df['bedrooms'].median())
df['bathrooms'] = df['bathrooms'].fillna(df['bathrooms'].median())
```

**Output**

```text
Zero Bedrooms: 13
Zero Bathrooms: 10
```


### Code Cell 7

```python
df.drop_duplicates(inplace=True)

print("Dataset Shape After Cleaning:", df.shape)
```

**Output**

```text
Dataset Shape After Cleaning: (21613, 21)
```


### Code Cell 8

```python
df['date'] = pd.to_datetime(df['date'], errors='coerce')

df['sale_year'] = df['date'].dt.year

df['sale_month'] = df['date'].dt.month

display(df[['date', 'sale_year', 'sale_month']].head())
```

**Output**

```text
        date  sale_year  sale_month
0 2014-10-13       2014          10
1 2014-12-09       2014          12
2 2015-02-25       2015           2
3 2014-12-09       2014          12
4 2015-02-18       2015           2
```


### Code Cell 9

```python
df['house_age'] = df['sale_year'] - df['yr_built']

df['renovation_age'] = np.where(
    df['yr_renovated'] > 0,
    df['sale_year'] - df['yr_renovated'],
    np.nan
)

display(df[['sale_year', 'yr_built',
            'yr_renovated', 'house_age',
            'renovation_age']].head())
```

**Output**

```text
   sale_year  yr_built  yr_renovated  house_age  renovation_age
0       2014      1955             0         59             NaN
1       2014      1951          1991         63            23.0
2       2015      1933             0         82             NaN
3       2014      1965             0         49             NaN
4       2015      1987             0         28             NaN
```


### Code Cell 10

```python
df['house_age'] = df['sale_year'] - df['yr_built']

df['renovation_age'] = np.where(
    df['yr_renovated'] > 0,
    df['sale_year'] - df['yr_renovated'],
    np.nan
)

display(df[['sale_year', 'yr_built',
            'yr_renovated', 'house_age',
            'renovation_age']].head())
```

**Output**

```text
   sale_year  yr_built  yr_renovated  house_age  renovation_age
0       2014      1955             0         59             NaN
1       2014      1951          1991         63            23.0
2       2015      1933             0         82             NaN
3       2014      1965             0         49             NaN
4       2015      1987             0         28             NaN
```


### Code Cell 11

```python
df['price_per_sqft_living'] = (
    df['price'] / df['sqft_living'].replace(0, np.nan)
)

df['price_per_sqft_lot'] = (
    df['price'] / df['sqft_lot'].replace(0, np.nan)
)

display(df[['price', 'sqft_living', 'sqft_lot',
            'price_per_sqft_living',
            'price_per_sqft_lot']].head())
```

**Output**

```text
      price  sqft_living  sqft_lot  price_per_sqft_living  price_per_sqft_lot
0  221900.0         1180      5650             188.050847           39.274336
1  538000.0         2570      7242             209.338521           74.288870
2  180000.0          770     10000             233.766234           18.000000
3  604000.0         1960      5000             308.163265          120.800000
4  510000.0         1680      8080             303.571429           63.118812
```


### Code Cell 12

```python
plt.figure(figsize=(8, 5))

sns.boxplot(x=df['price'])

plt.title("Box Plot of House Prices")
plt.xlabel("Price")

plt.show()
```

**Output**

```text
<Figure size 800x500 with 1 Axes>
```

<img width="644" height="470" alt="image" src="https://github.com/user-attachments/assets/c8db4cc4-2abe-4c05-b569-3ca228586171" />



### Code Cell 13

```python
plt.figure(figsize=(8, 5))

sns.boxplot(x=df['sqft_living'])

plt.title("Box Plot of Living Area")
plt.xlabel("Living Area (sqft)")

plt.show()
```

**Output**

```text
<Figure size 800x500 with 1 Axes>
```

<img width="658" height="470" alt="image" src="https://github.com/user-attachments/assets/cbc1ff14-908d-4a55-ba25-30a7ba2c567c" />



### Code Cell 14

```python
plt.figure(figsize=(8, 5))

sns.boxplot(x=df['sqft_lot'])

plt.title("Box Plot of Lot Area")
plt.xlabel("Lot Area (sqft)")

plt.show()
```

**Output**

```text
<Figure size 800x500 with 1 Axes>
```
<img width="644" height="470" alt="image" src="https://github.com/user-attachments/assets/8fe4777f-34a0-470a-ad98-b482aa49c504" />



### Code Cell 15

```python
plt.figure(figsize=(8, 5))

sns.boxplot(x=df['price_per_sqft_living'])

plt.title("Box Plot of Price Per Square Foot")
plt.xlabel("Price Per Sqft Living")

plt.show()
```

**Output**

```text
<Figure size 800x500 with 1 Axes>
```

<img width="644" height="470" alt="image" src="https://github.com/user-attachments/assets/608c2525-6863-463e-80bd-ccb31f2d2334" />



### Code Cell 16

```python
columns = [
    'price',
    'sqft_living',
    'sqft_lot',
    'price_per_sqft_living',
    'price_per_sqft_lot'
]

for col in columns:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[
        (df[col] < lower_bound) |
        (df[col] > upper_bound)
    ]

    print("\nColumn:", col)
    print("Lower Bound:", lower_bound)
    print("Upper Bound:", upper_bound)
    print("Number of Outliers:", len(outliers))
```

**Output**

```text

Column: price
Lower Bound: -162625.0
Upper Bound: 1129575.0
Number of Outliers: 1146

Column: sqft_living
Lower Bound: -257.5
Upper Bound: 4234.5
Number of Outliers: 572

Column: sqft_lot
Lower Bound: -3432.0
Upper Bound: 19160.0
Number of Outliers: 2425

Column: price_per_sqft_living
Lower Bound: -21.755305383022773
Upper Bound: 522.369953416149
Number of Outliers: 708

Column: price_per_sqft_lot
Lower Bound: -78.0590717299578
Upper Bound: 218.98734177215186
Number of Outliers: 1720
```


### Code Cell 17

```python
from scipy.stats import zscore

columns = [
    'price',
    'sqft_living',
    'sqft_lot',
    'price_per_sqft_living'
]

for col in columns:

    z_scores = zscore(df[col].dropna())

    outliers = np.abs(z_scores) > 3

    print("\nColumn:", col)
    print("Number of Outliers:", outliers.sum())
```

**Output**

```text

Column: price
Number of Outliers: 406

Column: sqft_living
Number of Outliers: 248

Column: sqft_lot
Number of Outliers: 347

Column: price_per_sqft_living
Number of Outliers: 336
```


### Code Cell 18

```python
df.to_csv("cleaned_house_sales.csv", index=False)

print("Cleaned dataset saved successfully!")
```

**Output**

```text
Cleaned dataset saved successfully!
```


### Code Cell 19

```python
print("Final Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nFinal Dataset:")
display(df.head(10))

print("\nStatistical Summary:")
display(df.describe())
```

**Output**

```text
Final Dataset Shape: (21613, 27)

Missing Values:
id                           0
date                         0
price                        0
bedrooms                     0
bathrooms                    0
sqft_living                  0
sqft_lot                     0
floors                       0
waterfront                   0
view                         0
condition                    0
grade                        0
sqft_above                   0
sqft_basement                0
yr_built                     0
yr_renovated                 0
zipcode                      0
lat                          0
long                         0
sqft_living15                0
sqft_lot15                   0
sale_year                    0
sale_month                   0
house_age                    0
renovation_age           20699
price_per_sqft_living        0
price_per_sqft_lot           0
dtype: int64

Duplicate Records:
0

Final Dataset:

           id       date      price  bedrooms  bathrooms  sqft_living  \
0  7129300520 2014-10-13   221900.0       3.0       1.00         1180   
1  6414100192 2014-12-09   538000.0       3.0       2.25         2570   
2  5631500400 2015-02-25   180000.0       2.0       1.00          770   
3  2487200875 2014-12-09   604000.0       4.0       3.00         1960   
4  1954400510 2015-02-18   510000.0       3.0       2.00         1680   
5  7237550310 2014-05-12  1225000.0       4.0       4.50         5420   
6  1321400060 2014-06-27   257500.0       3.0       2.25         1715   
7  2008000270 2015-01-15   291850.0       3.0       1.50         1060   
8  2414600126 2015-04-15   229500.0       3.0       1.00         1780   
9  3793500160 2015-03-12   323000.0       3.0       2.50         1890   

   sqft_lot  floors  waterfront  view  ...      lat     long  sqft_living15  \
0      5650     1.0           0     0  ...  47.5112 -122.257           1340   
1      7242     2.0           0     0  ...  47.7210 -122.319           1690   
2     10000     1.0           0     0  ...  47.7379 -122.233           2720   
3      5000     1.0           0     0  ...  47.5208 -122.393           1360   
4      8080     1.0           0     0  ...  47.6168 -122.045           1800   
5    101930     1.0           0     0  ...  47.6561 -122.005           4760   
6      6819     2.0           0     0  ...  47.3097 -122.327           2238   
7      9711     1.0           0     0  ...  47.4095 -122.315           1650   
8      7470     1.0           0     0  ...  47.5123 -122.337           1780   
9      6560     2.0           0     0  ...  47.3684 -122.031           2390   

   sqft_lot15  sale_year  sale_month  house_age  renovation_age  \
0        5650       2014          10         59             NaN   
1        7639       2014          12         63            23.0   
2        8062       2015           2         82             NaN   
3        5000       2014          12         49             NaN   
4        7503       2015           2         28             NaN   
5      101930       2014           5         13             NaN   
6        6819       2014           6         19             NaN   
7        9711       2015           1         52             NaN   
8        8113       2015           4         55             NaN   
9        7570       2015           3         12             NaN   

   price_per_sqft_living  price_per_sqft_lot  
0             188.050847           39.274336  
1             209.338521           74.288870  
2             233.766234           18.000000  
3             308.163265          120.800000  
4             303.571429           63.118812  
5             226.014760           12.018052  
6             150.145773           37.762135  
7             275.330189           30.053548  
8             128.932584           30.722892  
9             170.899471           49.237805  

[10 rows x 27 columns]


Statistical Summary:

                 id                           date         price  \
count  2.161300e+04                          21613  2.161300e+04   
mean   4.580302e+09  2014-10-29 04:38:01.959931648  5.400881e+05   
min    1.000102e+06            2014-05-02 00:00:00  7.500000e+04   
25%    2.123049e+09            2014-07-22 00:00:00  3.219500e+05   
50%    3.904930e+09            2014-10-16 00:00:00  4.500000e+05   
75%    7.308900e+09            2015-02-17 00:00:00  6.450000e+05   
max    9.900000e+09            2015-05-27 00:00:00  7.700000e+06   
std    2.876566e+09                            NaN  3.671272e+05   

           bedrooms     bathrooms   sqft_living      sqft_lot        floors  \
count  21613.000000  21613.000000  21613.000000  2.161300e+04  21613.000000   
mean       3.372646      2.115798   2079.899736  1.510697e+04      1.494309   
min        1.000000      0.500000    290.000000  5.200000e+02      1.000000   
25%        3.000000      1.750000   1427.000000  5.040000e+03      1.000000   
50%        3.000000      2.250000   1910.000000  7.618000e+03      1.500000   
75%        4.000000      2.500000   2550.000000  1.068800e+04      2.000000   
max       33.000000      8.000000  13540.000000  1.651359e+06      3.500000   
std        0.926423      0.768823    918.440897  4.142051e+04      0.539989   

         waterfront          view  ...           lat          long  \
count  21613.000000  21613.000000  ...  21613.000000  21613.000000   
mean       0.007542      0.234303  ...     47.560053   -122.213896   
min        0.000000      0.000000  ...     47.155900   -122.519000   
25%        0.000000      0.000000  ...     47.471000   -122.328000   
50%        0.000000      0.000000  ...     47.571800   -122.230000   
75%        0.000000      0.000000  ...     47.678000   -122.125000   
max        1.000000      4.000000  ...     47.777600   -121.315000   
std        0.086517      0.766318  ...      0.138564      0.140828   

       sqft_living15     sqft_lot15     sale_year    sale_month     house_age  \
count   21613.000000   21613.000000  21613.000000  21613.000000  21613.000000   
mean     1986.552492   12768.455652   2014.322954      6.574423     43.317818   
min       399.000000     651.000000   2014.000000      1.000000     -1.000000   
25%      1490.000000    5100.000000   2014.000000      4.000000     18.000000   
50%      1840.000000    7620.000000   2014.000000      6.000000     40.000000   
75%      2360.000000   10083.000000   2015.000000      9.000000     63.000000   
max      6210.000000  871200.000000   2015.000000     12.000000    115.000000   
std       685.391304   27304.179631      0.467616      3.115308     29.375493   

       renovation_age  price_per_sqft_living  price_per_sqft_lot  
count      914.000000           21613.000000        21613.000000  
mean        18.443107             264.156594           88.966710  
min         -1.000000              87.588235            0.163119  
25%          7.000000             182.291667           33.333333  
50%         15.000000             244.644550           59.223301  
75%         27.000000             318.322981          107.594937  
max         80.000000             810.138889         2027.208539  
std         15.528920             110.060793           94.055247  

[8 rows x 27 columns]
```


### Code Cell 20

```python
plt.figure(figsize=(10, 6))

sns.regplot(
    data=df,
    x='sqft_living',
    y='price',
    scatter_kws={'alpha': 0.3},
    line_kws={'color': 'red'}
)

plt.title("Living Area vs House Price")
plt.xlabel("Living Area (sqft)")
plt.ylabel("House Price")
plt.show()
```

**Output**

```text
<Figure size 1000x600 with 1 Axes>
```

<img width="844" height="547" alt="image" src="https://github.com/user-attachments/assets/0a5dff9e-4839-45c3-8426-e519ea9f75d9" />



### Code Cell 21

```python
plt.figure(figsize=(12, 6))

sns.boxplot(data=df, x='grade', y='price')

plt.title("House Price Distribution Across Property Grades")
plt.xlabel("Property Grade")
plt.ylabel("House Price")
plt.show()
```

**Output**

```text
<Figure size 1200x600 with 1 Axes>
```

<img width="988" height="547" alt="image" src="https://github.com/user-attachments/assets/d9a851d6-0d24-4648-9f57-87a1800d1fb9" />


### Code Cell 22

```python
plt.figure(figsize=(8, 6))

sns.boxplot(data=df, x='waterfront', y='price')

plt.title("House Price: Waterfront vs Non-Waterfront")
plt.xlabel("Waterfront (0 = No, 1 = Yes)")
plt.ylabel("House Price")
plt.show()
```

**Output**

```text
<Figure size 800x600 with 1 Axes>
```

<img width="678" height="547" alt="image" src="https://github.com/user-attachments/assets/d8ae90de-959a-45c3-847a-87f215ae2274" />



### Code Cell 23

```python
plt.figure(figsize=(12, 8))

scatter = plt.scatter(
    df['long'],
    df['lat'],
    c=df['price'],
    cmap='viridis',
    alpha=0.6,
    s=10
)

plt.colorbar(scatter, label='House Price')

plt.title("Geographic Distribution of House Prices")
plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.show()
```

**Output**

```text
<Figure size 1200x800 with 2 Axes>
```

<img width="939" height="701" alt="image" src="https://github.com/user-attachments/assets/320ac67a-f343-425a-962c-001e521de6b1" />



### Code Cell 24

```python
location_analysis = df.groupby(
    ['lat', 'long']
).agg(
    average_price=('price', 'mean'),
    property_count=('price', 'count'),
    median_price=('price', 'median')
).reset_index()

high_value_locations = location_analysis.sort_values(
    by='average_price',
    ascending=False
)

print("Top 10 High-Value Locations:")
display(high_value_locations.head(10))
```

**Output**

```text
Top 10 High-Value Locations:

           lat     long  average_price  property_count  median_price
12965  47.6298 -122.323      7700000.0               1     7700000.0
14119  47.6500 -122.214      7062500.0               1     7062500.0
13008  47.6305 -122.240      6885000.0               1     6885000.0
12919  47.6289 -122.233      5570000.0               1     5570000.0
12653  47.6232 -122.220      5350000.0               1     5350000.0
9878   47.5631 -122.210      5300000.0               1     5300000.0
15553  47.6767 -122.211      5110800.0               1     5110800.0
9536   47.5570 -122.210      4668000.0               1     4668000.0
19774  47.7493 -122.280      4500000.0               1     4500000.0
12520  47.6208 -122.219      4489000.0               1     4489000.0
```


### Code Cell 25

```python

```

**Output:** No saved output for this cell.


## Notes
- Outputs are reproduced from the notebook as saved when it was uploaded.
- Cells without saved output are marked accordingly.
- Run the notebook in Jupyter Notebook or Google Colab to regenerate outputs.
