# Python Data Analysis — Quick Reference

## Pandas

```python
import pandas as pd
```

Two fundamental data structures:

- **DataFrame:** 2D table with named columns.
- **Series:** 1D collection, such as a single DataFrame column.

Example of synthetic website visits:

| website | packets | bytes | duration |
|---|---:|---:|---:|
| Wikipedia | 120 | 84000 | 1.2 |
| YouTube | 350 | 240000 | 2.5 |

### Loading and inspecting data

```python
df = pd.read_csv("visits.csv")

df.head()       # First rows
df.shape        # Number of rows and columns
df.columns      # Column names
df.info()       # Types and missing values
df.describe()   # Descriptive statistics
```

### Selecting columns

```python
df["packets"]                # Series
df[["packets", "bytes"]]     # DataFrame
```

### Boolean indexing

Select rows satisfying a condition.

```python
df[df["packets"] > 100]

df[df["website"] == "Wikipedia"]
```

### Feature engineering

Create new features from existing data.

```python
df["avg_packet_size"] = df["bytes"] / df["packets"]
```

Each row now contains an additional numerical feature.

### Grouping and aggregation

```python
df.groupby("website")["packets"].mean()
```

Groups rows by website and computes the average packet count for each website.

```python
df["website"].unique()
```

Returns the distinct website labels.

## NumPy

```python
import numpy as np
```

Provides multidimensional arrays and efficient numerical operations.

### Vectorization

Perform operations on entire arrays without explicitly writing Python loops.

```python
a = np.array([100, 200, 300])
b = np.array([2, 3, 4])

print(a * b)
```

Output:

```text
[200 600 1200]
```

Multiplication is element-wise.

### Converting pandas to NumPy

```python
packets = df["packets"].to_numpy()
```

### Descriptive statistics

```python
np.mean(packets)
np.std(packets)
np.min(packets)
np.max(packets)
```

## Matplotlib

```python
import matplotlib.pyplot as plt
```

### Scatter plot

```python
plt.scatter(df["packets"], df["bytes"])

plt.xlabel("Packet count")
plt.ylabel("Total bytes")
plt.title("Packets vs. transferred bytes")

plt.show()
```

