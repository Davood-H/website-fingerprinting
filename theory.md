# Phase 1 — Python Data Analysis & Machine Learning Foundations

Website-fingerprinting preparation project | Phase 1 completed: November 30, 2026

This reference covers the theory, Python interfaces and scientific principles studied in Tasks 1.1–1.5. It uses synthetic website visits to illustrate the ML workflow. These examples are not evidence that real encrypted traffic can be classified reliably.

## Contents

1. [Python environment and reproducibility](#1-python-environment-and-reproducibility)
2. [Pandas](#2-pandas)
3. [NumPy and descriptive statistics](#3-numpy-and-descriptive-statistics)
4. [Matplotlib and exploratory data analysis](#4-matplotlib-and-exploratory-data-analysis)
5. [Machine learning foundations](#5-machine-learning-foundations)
6. [Training and testing](#6-training-and-testing)
7. [k-Nearest Neighbors (k-NN)](#7-k-nearest-neighbors-k-nn)
8. [Feature scaling and standardization](#8-feature-scaling-and-standardization)
9. [Decision trees](#9-decision-trees)
10. [Random forest](#10-random-forest)
11. [Evaluation, generalization and data leakage](#11-evaluation-generalization-and-data-leakage)
12. [Phase 1 experimental results](#12-phase-1-experimental-results)
13. [Mistakes](#13-mistakes)
14. [Documentation](#14-documentation)

---

## 1. Python environment and reproducibility

### Virtual environments

A Python virtual environment (`venv`) isolates a project's Python dependencies. It is not a virtual machine: it uses the same operating system and an existing Python installation.

Different projects may require different libraries or versions of the same library. Installing everything globally can cause dependency conflicts.

```bash
python3 --version
git --version
```

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas matplotlib scikit-learn
```

- `python3 -m venv .venv`: executes the `venv` module and creates an environment in `.venv/`.
- `source .venv/bin/activate`: changes the current shell's environment so the virtual environment's executables take priority.
- `python -m pip`: runs pip with the selected Python interpreter, reducing the risk of using the wrong pip installation.

### Checking the environment

```bash
which python
python -c "import sys; print(sys.prefix, sys.base_prefix)"
python -m pip list
```

For a standard Python `venv`:

- `sys.prefix`: the current Python environment's prefix.
- `sys.base_prefix`: the base Python installation's prefix.
- Inside a `venv`, the two prefixes differ.

In our macOS setup, the base interpreter was Anaconda's Python and the active prefix was the project's `.venv`. Seeing both `(.venv)` and `(base)` in the shell means Conda base is also active; this is not necessarily a problem, although mixing environment managers can complicate configuration.


### Dependency management

```bash
python -m pip freeze > requirements.txt
```

`pip freeze` lists installed Python distributions with their versions, including transitive dependencies, subject to its default exclusions. Shell redirection (`>`) writes the output into a file.

Someone cloning the repository can recreate a compatible environment with:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` helps reproduce the environment but does not capture everything (e.g. Python version, OS, system libraries, browser version, or capture tools).

### Git and `.gitignore`

Commit the source code and `requirements.txt`, not the installed environment.

```gitignore
venv/
.venv/
env/

__pycache__/
*.py[cod]
```

Reasons not to commit `.venv/`:

- Large and redundant: packages can be installed again.
- Nonportable: binaries may be specific to the OS, CPU architecture or Python version.
- May contain machine-specific absolute paths.
- Sensitive data is not the primary reason, but secrets should never be committed either.

### Libraries used

| Library | Purpose |
|---|---|
| pandas | Structured data manipulation |
| NumPy | Numerical arrays and operations |
| Matplotlib | Data visualization |
| scikit-learn | ML classifiers, preprocessing and evaluation |

**Reproducibility:** another researcher should be able to reproduce the experiment's procedure, environment and results as closely as possible. Dependency versions and random seeds help, but do not guarantee reproducibility alone.

---

## 2. Pandas

```python
import pandas as pd
```

Two fundamental data structures:

- **DataFrame:** a two-dimensional table with labeled rows (index) and named columns. Rows share a structure; they are not necessarily statistically correlated.
- **Series:** a one-dimensional collection of values with an index. A single DataFrame column is usually a Series, but a Series can also exist independently.

The index is separate from the data columns. A DataFrame may contain columns of different data types.

### Example dataset used throughout Phase 1

`exercises/visits.csv`:

```csv
website,packets,bytes,duration
Wikipedia,120,84000,1.2
Wikipedia,135,92000,1.5
GitHub,240,180000,2.1
GitHub,255,195000,2.4
YouTube,520,630000,3.8
YouTube,580,710000,4.2
```

Each row represents one synthetic website visit. `packets` counts packets, `bytes` is total transferred bytes, and `duration` is the visit duration in seconds.

### Loading and inspecting data

```python
df = pd.read_csv("exercises/visits.csv")

print(df.head(3))
print(df.shape)
print(df.dtypes)
```

| Interface | Input / purpose | Return value |
|---|---|---|
| `pd.read_csv(path)` | Read a CSV; infer header and types by default | DataFrame |
| `df.head(n)` | First `n` rows (default 5) | DataFrame |
| `df.tail(n)` | Last `n` rows (default 5) | DataFrame |
| `df.shape` | Dimensions | Tuple `(rows, columns)` |
| `df.columns` | Column names | Index |
| `df.index` | Row labels | Index |
| `df.dtypes` | Data type of each column | Series |
| `df.info()` | Print structure, types, non-null counts and memory summary | `None` |
| `df.describe()` | Descriptive statistics, mainly numerical columns by default | DataFrame |
| `type(obj)` | Inspect Python object type | Python type |

`shape`, `columns`, `index` and `dtypes` are attributes, not methods, so no parentheses are required.

`df.shape` is `(6, 4)` for the original dataset. Python scripts do not automatically print standalone expressions; use `print()` to display returned objects.

**Relative paths:** paths such as `exercises/visits.csv` are resolved relative to the current working directory, not necessarily the Python script's directory. Use the exact folder capitalization and run the exercises from the repository root.

### Selecting columns

```python
df["packets"]                 # Series, shape (6,)
df[["packets"]]               # DataFrame, shape (6, 1)
df[["packets", "bytes"]]      # DataFrame, shape (6, 2)
```

The distinction between a one-dimensional Series and a two-dimensional DataFrame with one column matters for ML interfaces.

### Boolean indexing

Select rows satisfying a condition.

```python
mask = df["packets"] > 200
filtered_df = df[mask]
```

Equivalent shorter form:

```python
filtered_df = df[df["packets"] > 200]
print(filtered_df)
```

The first expression returns a Boolean Series with one value per row:

```text
0    False
1    False
2     True
3     True
4     True
5     True
```

The second expression applies that mask and returns a DataFrame containing the matching rows. The original DataFrame is not modified by filtering alone.

```python
website_df = df[df["website"] == "Wikipedia"]
```

This selects all visits to Wikipedia, keeping all columns.

### Feature engineering

Create new features from existing data.

```python
df["avg_packet_size"] = df["bytes"] / df["packets"]
```

Pandas performs element-wise division between the two Series, aligning values by index. This creates a new column without an explicit loop.

For example, the first Wikipedia visit has `84000 / 120 = 700` bytes per packet on average.

**Important:** the bytes and packet counts must describe the same set of packets. In real traces, handle zero packet counts before dividing and define what bytes are counted (e.g. frame lengths or IP lengths).

### Grouping and aggregation

```python
df.groupby("website")["packets"].mean()
```

This is best understood as **three independent operations**:

```python
groups = df.groupby("website")       # DataFrameGroupBy
packet_groups = groups["packets"]     # SeriesGroupBy
result = packet_groups.mean()        # Series
```

1. **Group:** organize the six original rows into three groups according to the website name. No rows are eliminated by grouping alone.
2. **Select:** retain the packet-count column within each group. There are still six packet-count values.
3. **Aggregate:** apply the mean separately to each group, producing one value per website.

A useful conceptual mental model for the intermediate packet groups is a dictionary:

```python
{
    "Wikipedia": [120, 135],
    "GitHub": [240, 255],
    "YouTube": [520, 580]
}
```

This illustrates the grouping logic, not pandas' actual internal representation.

The result of `.mean()` is **one Series**, not two separate Series. Website names are the index and the averages are the values:

```text
website
GitHub       247.5
Wikipedia    127.5
YouTube      550.0
Name: packets, dtype: float64
```

| Expression | Return type | Contents |
|---|---|---|
| `df` | DataFrame | 6 original rows |
| `df.groupby("website")` | DataFrameGroupBy | 6 rows organized into 3 groups |
| `groups["packets"]` | SeriesGroupBy | 6 packet counts across 3 groups |
| `groups["packets"].mean()` | Series | 3 aggregated values |

The general pattern is **split → apply → combine**. The grouping and aggregation do not modify the original DataFrame.

#### Other aggregations

| Interface | Meaning |
|---|---|
| `groups["packets"].mean()` | Mean packet count per website |
| `.sum()` | Sum of values in each group |
| `.min()` | Minimum value in each group |
| `.max()` | Maximum value in each group |
| `.std()` | Standard deviation within each group |
| `.count()` | Number of non-missing values in each group |
| `groups.size()` | Number of rows in each group, regardless of missing values |

For our example dataset:

| Website (index) | Maximum packets | Sum of packets |
|---|---:|---:|
| GitHub | 255 | 495 |
| Wikipedia | 135 | 255 |
| YouTube | 580 | 1100 |

#### Iterating over groups

```python
for name, group in df.groupby("website"):
    print(name)    # Group key (website name)
    print(group)   # DataFrame containing rows of that group
```

#### Comparison with SQL

```sql
SELECT website, AVG(packets)
FROM visits
GROUP BY website;
```

This is logically equivalent to the pandas mean aggregation for our dataset. Pandas lets us express the intermediate grouping and selection separately.

### Distinct values and class distributions

```python
df["website"].unique()
df["website"].value_counts()
```

- `unique()`: returns the distinct values (normally a NumPy array, or an extension array depending on dtype), in order of first appearance.
- `value_counts()`: returns a Series with distinct labels as the index and their counts as values. Missing values are excluded by default.
- `value_counts(normalize=True)`: returns relative frequencies instead of counts.

These operations are useful to verify class balance.

### Checking index alignment

```python
a = pd.Index([0, 2, 4])
b = pd.Index([0, 2, 4])
c = pd.Index([4, 2, 0])

print(a.equals(b))   # True
print(a.equals(c))   # False
```

`Index.equals()` checks whether index elements match in the same order. It is particularly useful for checking whether training features and labels refer to corresponding rows after splitting a DataFrame and Series.

---

## 3. NumPy and descriptive statistics

```python
import numpy as np
```

NumPy provides efficient numerical operations on multidimensional arrays (`ndarray`). Unlike pandas, NumPy arrays do not have pandas-style index and column labels. Arrays generally have a single dtype and can have one, two or more dimensions.

| Object | Dimensions | Labels |
|---|---|---|
| DataFrame | 2D | Row index and column names |
| Series | 1D | Index and optional name |
| NumPy array | N-dimensional | Positional indexing, no pandas labels |

Many NumPy functions can also operate directly on numerical pandas Series.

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

Multiplication is element-wise. Compare Python list multiplication with NumPy array multiplication:

```python
[1, 2, 3] * 2              # [1, 2, 3, 1, 2, 3]
np.array([1, 2, 3]) * 2    # array([2, 4, 6])
```

Vectorization often makes numerical code faster and clearer because the underlying library performs the operation rather than a Python-level loop.

### Converting pandas to NumPy

```python
packets = df["packets"].to_numpy()
X_array = df[["packets", "bytes", "duration"]].to_numpy()
```

- `Series.to_numpy()` returns a 1D NumPy array of the values, without the Series index or name.
- `DataFrame.to_numpy()` returns a 2D NumPy array of the values, without row or column labels. Mixed input dtypes may be coerced to a common dtype.
- Conversion is not always necessary: scikit-learn accepts many pandas objects directly.

### Descriptive statistics

```python
np.mean(packets)
np.std(packets)
np.min(packets)
np.max(packets)
```

| Interface | Meaning |
|---|---|
| `np.mean(a)` | Arithmetic mean |
| `np.std(a)` | Standard deviation (population convention by default) |
| `np.var(a)` | Variance |
| `np.min(a)` | Minimum |
| `np.max(a)` | Maximum |

For a numerical array, these return a single statistic across all elements by default. An optional `axis` can specify the dimension along which a statistic is computed.

### Mean, variance and standard deviation

The **mean** describes the central value of a collection:

$$\mu = \frac{1}{n}\sum_{i=1}^{n}x_i$$

The **population variance** measures average squared deviation from the mean:

$$\sigma^2 = \frac{1}{n}\sum_{i=1}^{n}(x_i-\mu)^2$$

The **standard deviation** is the square root of the variance:

$$\sigma = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(x_i-\mu)^2}$$

Unlike variance, standard deviation has the same units as the original measurements.

```python
np.std(packets)          # ddof=0, divide by n
np.std(packets, ddof=1)  # divide by n-1, usual sample convention

df["packets"].mean()
df["packets"].std()      # pandas defaults to ddof=1
```

NumPy and pandas can therefore produce different standard deviations for the same data. Use a consistent convention and know which one your tool applies. The `ddof=1` convention is commonly used when estimating population variance from a sample; it does not make the standard deviation itself exactly unbiased.

### Interpreting variability

Suppose we collect 50 visits per website:

| Website | Mean packet count | Standard deviation |
|---|---:|---:|
| A | 200 | 5 |
| B | 200 | 80 |

- A tends to generate a consistent number of packets per visit.
- B generates a more variable number of packets per visit.
- Their means alone cannot distinguish this difference in variability.
- These statistics do not tell us the exact shape of the distribution, nor do they say anything about the **size of individual packets**.

**Packet count ≠ packet size.** Standard deviation of packet counts across visits measures variability in the number of packets, not variability in the bytes of individual packets.

---

## 4. Matplotlib and exploratory data analysis

```python
import matplotlib.pyplot as plt
```

`matplotlib.pyplot` provides the convenient plotting interface. Importing `matplotlib as plt` is not the same thing.

### Scatter plot

A scatter plot represents each observation as a point with an X and Y coordinate.

```python
plt.scatter(df["packets"], df["bytes"])

plt.xlabel("Packet count")
plt.ylabel("Total bytes")
plt.title("Packets vs. transferred bytes")
plt.show()
```

| Interface | Meaning |
|---|---|
| `plt.scatter(x, y)` | Add points using two equally sized sequences; returns a PathCollection |
| `color` | Point color (optional scatter argument) |
| `label` | Group name for a legend (optional scatter argument) |
| `s` | Marker area (optional scatter argument) |
| `alpha` | Opacity (optional scatter argument) |
| `plt.xlabel(text)` | Horizontal axis label |
| `plt.ylabel(text)` | Vertical axis label |
| `plt.title(text)` | Plot title |
| `plt.legend()` | Display group labels |
| `plt.show()` | Display figures |
| `plt.savefig(path)` | Save current figure to a file (usually call before `show()`) |

### Plotting multiple classes

```python
websites = df["website"].unique()

for website in websites:
    website_df = df[df["website"] == website]
    plt.scatter(website_df["packets"], website_df["bytes"], label=website)

plt.xlabel("Packet count")
plt.ylabel("Total bytes")
plt.title("Website traffic characteristics")
plt.legend()
plt.show()
```

Each iteration filters the dataset to one website and adds its observations to the same figure. Matplotlib's default color cycle gives successive scatter calls different colors until the cycle repeats.

Pandas also has a plotting interface that uses Matplotlib by default:

```python
df.plot.scatter(x="packets", y="bytes")
plt.show()
```

### Exploratory data analysis (EDA)

EDA means inspecting, summarizing and visualizing a dataset before modeling it.

| Operation | Scientific purpose |
|---|---|
| Inspect dimensions and types | Understand the dataset structure |
| Mean and standard deviation | Understand central values and variability |
| Filtering | Investigate subsets |
| Feature engineering | Create candidate measurements |
| Groupby | Compare classes |
| Scatter plots | Identify possible patterns and overlaps |

For the synthetic data, a new observation with 260 packets and 200,000 bytes appears close to GitHub visits. This motivates nearest-neighbor classification. It is not proof of reliability, and visually judging distance may be misleading when features have different scales.

---

## 5. Machine learning foundations

### Traditional programming vs. machine learning

Traditional programming: data + explicitly specified rules → answers.

Supervised machine learning: data + known answers → learning algorithm → fitted model.

Prediction: new data + fitted model → predicted answers.

For website fingerprinting, instead of manually writing rules such as `if packets > 500`, we give the model examples of website visits and their true identities. It learns a predictive relationship from those examples.

### Types of ML

| Type | Objective | Example |
|---|---|---|
| Supervised learning | Learn from labeled data | Identify a website from its traffic |
| Unsupervised learning | Find patterns without labels | Cluster similar traffic traces |
| Reinforcement learning | Learn through actions and rewards | Train a game-playing agent |

Our project is supervised learning because we know the website associated with every recorded training visit. Unsupervised learning could be useful for discovering unexpected patterns, but it solves a different problem.

### Classification vs. regression

| Problem | Output | Example |
|---|---|---|
| Classification | Discrete class | Which website was visited? |
| Regression | Numerical target | How long will a download take? |

Our experiment is **supervised multiclass classification**: predict one of several known website categories. This is a closed-world setup; we are not yet evaluating visits to websites outside that set.

### Samples, features, labels and classes

| Term | Definition | Website-fingerprinting example |
|---|---|---|
| Sample / observation | One data example | One visit |
| Feature | Measurable input characteristic | Packet count, total bytes, duration |
| Feature vector | All input measurements for one sample | `[120, 84000, 1.2]` |
| Label / target | Correct answer for a sample | `Wikipedia` |
| Class | One possible target category | Wikipedia, GitHub, YouTube |
| Dataset | Collection of observations | All recorded visits |
| Feature space | Space whose coordinates are features | A 3D space for three features |

Labels exist in both the training and test sets. Training labels are used to fit the classifier; test labels are used only to evaluate its predictions.

### Feature matrix X and label vector y

```python
X = df[["packets", "bytes", "duration"]]
y = df["website"]
```

- `X` is a 2D DataFrame of shape `(6, 3)` — six observations and three features.
- `y` is a 1D Series of shape `(6,)` — six corresponding labels.
- Each row of `X` must correspond to the correct element of `y` in the same order.
- For 1,000 visits and 20 websites, there are 1,000 samples and 20 classes; the number of features depends on the extracted measurements.

The `website` label must not appear in `X`. Otherwise the model is given the answer that it is supposed to predict (**target leakage**).

### Features, parameters and hyperparameters

| Concept | Meaning | Example |
|---|---|---|
| Feature | Input measurement | Packet count |
| Learned parameter / fitted state | Information learned from training data | Scaler means, tree thresholds |
| Hyperparameter | Configuration chosen before fitting | `n_neighbors`, `max_depth`, `n_estimators` |

A hyperparameter controls how the algorithm works. It is not an input measurement for an individual sample. It can be selected manually or by a tuning procedure using training/validation data.

---

## 6. Training and testing

### Why split the dataset?

We need to estimate how well a trained model performs on unseen data, not simply how well it reproduces examples it has already seen.

- **Training set:** features and labels used to fit the model and learn preprocessing statistics.
- **Test set:** held-out samples used for final evaluation; the model predicts their labels without access to those labels.

Analogy: memorizing practice exams and getting the exact same questions on the real exam does not demonstrate understanding.

### `train_test_split()`

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.5,
    random_state=42,
    shuffle=True,
    stratify=y
)
```

| Argument | Purpose |
|---|---|
| `X`, `y` | Corresponding feature matrix and label vector |
| `test_size` | Proportion reserved for testing (or an integer sample count) |
| `shuffle` | Whether to shuffle before splitting |
| `random_state` | Seed controlling reproducible randomness |
| `stratify` | Labels whose class proportions should be preserved as closely as possible |

**Random state ≠ shuffle ≠ stratify.**

- `shuffle=True` enables shuffling.
- `random_state=42` makes the random split reproducible with the same input and configuration. The number 42 is arbitrary. It is deterministic randomness, not a request for a different split every time.
- `stratify=y` tries to preserve the original class distribution in both subsets. It does not make an imbalanced dataset balanced.

Stratification needs sufficiently many observations per class and enough room for the classes in both sets. It cannot be used with `shuffle=False` in `train_test_split()`.

### Return values and types

The return order is **`X_train, X_test, y_train, y_test`**.

| Object | Type with our inputs | Shape |
|---|---|---|
| `X_train` | DataFrame | `(3, 3)` |
| `X_test` | DataFrame | `(3, 3)` |
| `y_train` | Series | `(3,)` |
| `y_test` | Series | `(3,)` |

Pandas input types and original indexes are preserved for this split. NumPy array inputs would return NumPy arrays.

### Verifying the split

```python
print(y_train.value_counts())
print(y_test.value_counts())

print(X_train.index.equals(y_train.index))
print(X_test.index.equals(y_test.index))
```

For our stratified 50/50 split, each of the three websites appears exactly once in each subset. The two alignment checks should return `True`.

A mistake made during Task 1.3 was to swap `y_train` and `y_test` in the unpacking assignment. With a 50/50 split, the two arrays have the same length and type, so Python and scikit-learn may not raise an error. The labels may no longer correspond to the samples, invalidating the model and evaluation.

**A program running without an exception does not prove that the experiment is scientifically correct.**

### Generalization and overfitting

- **Generalization:** the ability to make accurate predictions on new, unseen observations from the intended population.
- **Overfitting:** learning the training data too specifically, including noise and incidental patterns, rather than learning relationships that generalize.

| Model | Training accuracy | Test accuracy | Possible interpretation |
|---|---:|---:|---|
| A | 98% | 96% | Good generalization, if evaluation is valid |
| B | 100% | 40% | Possible severe overfitting |

A large train/test gap suggests overfitting but is not definitive proof. It can also result from different training and test distributions or an unrepresentative test set.

Training accuracy is useful for diagnosis, not a substitute for independent evaluation.

---
## 7. k-Nearest Neighbors (k-NN)

### Intuition and algorithm

k-NN predicts the class of an unseen sample based on similar labeled training samples:

1. Compute distances between the new feature vector and training feature vectors.
2. Select the `k` closest observations.
3. Predict the most represented class among those neighbors (uniform voting).

For distance-weighted voting, closer neighbors have greater influence.

k-NN is a **lazy learning** algorithm: during fitting, it mainly stores training samples and their labels and may prepare an efficient neighbor-search structure. Most of its work happens during prediction.

### Euclidean distance

For two feature vectors of dimension `d`:

$$d(\mathbf{a},\mathbf{b})=\sqrt{\sum_{i=1}^{d}(a_i-b_i)^2}$$

Example: points `(1, 1)` and `(4, 5)` have distance $\sqrt{3^2+4^2}=5$.

The feature space can have any number of dimensions; it is not restricted to a 2D grid. Euclidean distance is one possible metric, not the only one.

### Choosing k

- `k=1`: use the closest training example. Very sensitive to noise and outliers; often a high risk of overfitting.
- Larger `k`: average over more neighbors. Predictions may be more stable, but a very large `k` can ignore useful local structure (underfitting).
- `k` cannot exceed the number of fitted training samples when making predictions.
- `k` is a hyperparameter and should ultimately be chosen using validation data, not the final test set.

A tie in class votes does not necessarily imply a random prediction. Scikit-learn's usual uniform-vote behavior resolves tied classes by the first class in its sorted class ordering; ties between neighbors at the distance cutoff can also depend on training order.

With three training samples, one per website, and `k=3` using uniform weights, every sample gets the same three votes. The classifier effectively loses all discrimination. In our example, the tied class prediction would ordinarily be GitHub (the first sorted class).

### Scikit-learn interface

```python
from sklearn.neighbors import KNeighborsClassifier

model = KNeighborsClassifier(
    n_neighbors=1,
    weights="uniform",
    metric="euclidean"
)
```

| Parameter | Meaning |
|---|---|
| `n_neighbors` | Number of neighbors used during prediction |
| `weights="uniform"` | Equal votes |
| `weights="distance"` | Greater influence for closer neighbors |
| `metric="euclidean"` | Euclidean distance |

The constructor returns an unfitted estimator. Constructing the object does not train it.

### Common estimator interface

These methods are shared by the classifiers studied in Phase 1:

| Interface | Input | Return value / effect |
|---|---|---|
| `model.fit(X, y)` | 2D features and 1D labels | Fitted estimator itself; updates internal state |
| `model.predict(X)` | 2D matrix of observations | 1D NumPy array of predicted labels |
| `model.score(X, y)` | 2D features and correct 1D labels | Classification accuracy for these classifiers |
| `model.classes_` | Attribute available after fitting | Array of known class labels |

```python
model.fit(X_train, y_train)
predictions = model.predict(X_test)
train_accuracy = model.score(X_train, y_train)
test_accuracy = model.score(X_test, y_test)
```

`predict()` does not require labels. `score()` needs the correct labels so that predictions can be compared to them.

Even when predicting one sample, the feature input must remain two-dimensional. For example, a classifier fitted on two numerical features accepts `[[2, 3]]` with shape `(1, 2)`, rather than `[2, 3]` with shape `(2,)`. If fitted using a DataFrame with named columns, prefer a new DataFrame with matching column names and ordering.

```python
new_visit = pd.DataFrame(
    [[260, 200000, 2.3]],
    columns=["packets", "bytes", "duration"]
)
model.predict(new_visit)
```

A predicted class does not guarantee that the prediction is correct or that a new observation belongs to a known class.

---

## 8. Feature scaling and standardization

### Why scaling matters for k-NN

Suppose two observations differ as follows:

| Feature | Visit A | Visit B | Difference |
|---|---:|---:|---:|
| Packets | 200 | 300 | 100 |
| Bytes | 100,000 | 200,000 | 100,000 |
| Duration | 1 | 3 | 2 |

Their raw Euclidean distance is:

$$d=\sqrt{100^2+100000^2+2^2}$$

The byte difference overwhelmingly dominates the calculation. A feature having larger numerical units does not imply it is more informative. Even changing bytes into kilobytes can change nearest-neighbor results if the inputs are not scaled appropriately.

### Standardization (z-score)

For each feature separately:

$$z=\frac{x-\mu_{\text{train}}}{\sigma_{\text{train}}}$$

- `x`: original value.
- `mu_train`: mean of the feature calculated from the training samples.
- `sigma_train`: standard deviation calculated from the training samples.
- `z`: standardized value, expressing how many training standard deviations the observation lies above or below the mean.

Example: if the training mean is 100, the standard deviation is 20 and the new observation is 160, its standardized value is `(160 - 100) / 20 = 3`.

Nonconstant training features have mean approximately zero and population standard deviation one after standardization. For a constant feature, `StandardScaler` uses a scale factor of one to avoid division by zero.

Standardization puts features on comparable numerical scales. It does **not** guarantee equal predictive importance, nor does it turn an arbitrary distribution into a normal distribution or remove correlations between features.

### `StandardScaler` interface

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
```

| Interface | Purpose | Return value |
|---|---|---|
| `scaler.fit(X)` | Learn a mean and variance for each feature | Fitted scaler |
| `scaler.transform(X)` | Apply the stored statistics | NumPy array by default |
| `scaler.fit_transform(X)` | Fit and then transform | NumPy array by default |
| `scaler.mean_` | Learned means | 1D array |
| `scaler.var_` | Learned variances | 1D array |
| `scaler.scale_` | Learned scales (usually standard deviations) | 1D array |

`StandardScaler` uses the population variance convention (`ddof=0`). It operates column by column and does not need class labels.

### Correct preprocessing workflow

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model_scaled = KNeighborsClassifier(n_neighbors=1, metric="euclidean")
model_scaled.fit(X_train_scaled, y_train)
print(model_scaled.score(X_test_scaled, y_test))
```

**Learn only from training data. Apply what was learned to unseen data.**

Never fit preprocessing statistics on the final test set. There are two distinct errors to avoid:

| Incorrect approach | Why it is wrong |
|---|---|
| Fit a scaler on the entire dataset, then split | Test feature values influence training statistics: data leakage |
| Fit a separate scaler on the test set | The test and training data use different coordinate systems; also uses held-out data to learn preprocessing |

The correct approach is to split first, fit the scaler only on training features, and transform both subsets using the same scaler.

### Why independently scaling the test set is wrong

Training data: `[100, 200, 300]` (mean 200, population standard deviation about 81.65).

Test data: `[400, 500, 600]` (mean 500, population standard deviation about 81.65).

If we fit separate scalers, the training value 200 and the test value 500 both become zero. The classifier would treat these very different original values as identical.

Using the training statistics consistently, 200 becomes zero but 500 becomes approximately 3.67. The difference is preserved in the shared standardized coordinate system.

### Preprocessing after deployment

After fitting, reuse the trained scaler on every new observation, then pass the transformed features to the trained classifier:

```python
new_visit_scaled = scaler.transform(new_visit)
prediction = model_scaled.predict(new_visit_scaled)
```

Fitting a scaler on a single new observation would center its features at their own values, producing zeros by default and destroying the useful comparison with the training data. Keep the learned scaler together with the model.

### Raw vs. standardized k-NN

To compare scaling fairly, use the same original training/test split, the same labels, the same classifier configuration and two separate fitted classifiers. Only the preprocessing should differ.

On our tiny synthetic dataset, both classifiers achieved 100% accuracy. This does not demonstrate that feature scaling is unnecessary for real traffic data.

---

## 9. Decision trees

### Intuition

A decision tree predicts a class by applying a sequence of learned questions about individual features. For numerical inputs, a split is usually a threshold comparison (e.g. `bytes <= 139500`).

- **Root node:** initial question; contains all training samples reaching the tree.
- **Internal node:** another feature/threshold question.
- **Branch:** outcome of a question.
- **Leaf:** terminal node producing a class prediction (typically the most common class among its training observations) and a class probability distribution.

Unlike manually writing nested `if` statements, the algorithm chooses its questions and thresholds from the training data.

### Learning a tree

The decision tree considers candidate splits over features and thresholds. For numerical features, candidate thresholds are typically midpoints between consecutive distinct sorted training values.

At each node, it greedily chooses a split that reduces impurity as much as possible, then repeats on the child nodes until a stopping condition is reached.

**Greedy** means choosing the best available split now, rather than exhaustively finding the globally optimal tree. A greedy algorithm does not guarantee a globally optimal result.

### Gini impurity

Gini impurity measures how mixed the **class labels** are in one node, not how different the numerical feature values are.

$$G=1-\sum_{i=1}^{C}p_i^2$$

Here, `C` is the number of classes and `p_i` is the proportion of observations belonging to class `i` in that node.

It can also be interpreted as the probability of a mismatch when two class labels are drawn independently from the node's class distribution.

| Node composition | Gini impurity |
|---|---:|
| 100% Wikipedia | 0 |
| 90% Wikipedia, 10% GitHub | 0.18 |
| 50% Wikipedia, 50% GitHub | 0.50 |
| One third in each of three classes | 0.667 |

**Gini = 0 means all training samples reaching that node have the same class label.** It does not prove that future predictions at that node will all be correct.

### Weighted impurity after a split

A tree evaluates a proposed split using the sizes of its child nodes as weights:

$$G_{\text{split}}=\frac{n_L}{n}G_L+\frac{n_R}{n}G_R$$

where `n_L` and `n_R` are the numbers of observations in the left and right child nodes, and `n = n_L + n_R`.

The impurity reduction is:

$$\Delta G=G_{\text{parent}}-G_{\text{split}}$$

A better split generally gives a larger impurity reduction. Do not confuse the Gini impurity of a single node with the weighted criterion used to compare candidate splits.

### Overfitting in decision trees

A very deep tree can create highly specific rules, potentially isolating individual training samples and memorizing noise. A shallow tree is simpler, but an excessively shallow tree can miss real structure and underfit.

Depth controls the capacity of the model; it does not by itself prove that a model will overfit.

### `DecisionTreeClassifier` interface

```python
from sklearn.tree import DecisionTreeClassifier

tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    random_state=42
)

tree.fit(X_train, y_train)
print(tree.predict(X_test))
print(tree.score(X_test, y_test))
```

| Hyperparameter | Meaning |
|---|---|
| `criterion` | Measure of split quality, e.g. `gini` |
| `max_depth` | Maximum depth (root has depth zero); `None` allows unrestricted growth subject to other stopping rules |
| `min_samples_leaf` | Minimum samples permitted in a leaf |
| `random_state` | Controls reproducible randomness, including feature permutation and tie-breaking |

### Visualizing the fitted tree

```python
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

plot_tree(
    tree,
    feature_names=list(X.columns),
    class_names=list(tree.classes_),
    filled=True
)
plt.show()
```

`plot_tree()` creates a visualization and returns a list of annotation artists. `plt.show()` displays the figure in a normal interactive Python environment. `plt.figure(figsize=(12, 8))` before plotting is an optional way to make a larger, more readable figure.

| Argument | Purpose |
|---|---|
| `tree` | Fitted decision tree estimator |
| `feature_names` | Feature names in training column order |
| `class_names` | Class names in the estimator's class ordering |
| `filled` | Color nodes to illustrate class composition |

### Reading our actual decision tree

Training observations for our seeded split:

| Website | Packets | Bytes | Duration |
|---|---:|---:|---:|
| Wikipedia | 120 | 84,000 | 1.2 |
| GitHub | 255 | 195,000 | 2.4 |
| YouTube | 580 | 710,000 | 4.2 |

The tree learned these rules:

```text
bytes <= 139500?
├── True  → Wikipedia
└── False → duration <= 3.3?
             ├── True  → GitHub
             └── False → YouTube
```

The first threshold is `(84000 + 195000) / 2 = 139500`. The second is `(2.4 + 4.2) / 2 = 3.3`.

Our root has three samples, with one sample per class and Gini impurity `2/3`. The first split creates a pure Wikipedia node and a mixed two-sample node with Gini `0.5`. Its weighted impurity is `(1/3)*0 + (2/3)*0.5 = 1/3`. The second split makes both remaining leaves pure.

Fields displayed by `plot_tree()` in our experiment:

| Field | Meaning |
|---|---|
| `bytes <= 139500.0` | Learned feature and threshold |
| `gini` | Impurity of the current node |
| `samples` | Number of training observations reaching the node |
| `value` | Class counts as displayed in our plot (may be weighted or shown as proportions with other settings) |
| `class` | Predicted class if the node were a leaf; at an internal node the tree normally continues splitting |

Class ordering in our tree: `['GitHub', 'Wikipedia', 'YouTube']`.

- `[1, 1, 1]`: one observation of each class.
- `[0, 1, 0]`: one Wikipedia observation.
- `[1, 0, 0]`: one GitHub observation.
- `[0, 0, 1]`: one YouTube observation.

A tied node may show the first class in sorted order even when none has a majority. The displayed class at the root does not mean the tree always predicts that class.

---

## 10. Random forest

### Intuition: ensemble learning

A random forest combines many decision trees. Instead of relying on one potentially unstable tree, it trains diverse trees and aggregates their predictions.

Training 100 identical trees is pointless for improving predictions: they make the same decisions and the same errors. The benefit comes from reducing correlation between individual trees' errors so the ensemble can be more stable.

Randomness is a mechanism for encouraging diversity, not an objective in itself. A forest can still overfit, especially if the data or evaluation procedure is flawed.

### Two sources of randomness

#### 1. Bootstrap sampling (bagging)

Each tree is typically trained on a bootstrap sample: draw training observations **with replacement** from the original training set.

```text
Original set:     [A, B, C, D, E]
Bootstrap sample: [B, D, B, A, D]
```

- By default, draw as many observations as the original training set contains.
- Some observations appear multiple times; some are omitted entirely.
- The number of draws is the same, but the number of unique observations can be lower.
- Different trees receive different training samples.

Bootstrap sampling cannot create new independent training information. Increasing the number of trees does not replace collecting more independent observations.

#### 2. Random feature selection

At each split, the tree normally considers a randomly selected subset of the available features rather than all features. The subset can change at every node.

For example, a split might consider packet count and duration instead of bytes. This prevents a strong feature from necessarily dominating the structure of every tree, increasing diversity.

### Prediction: voting vs. probability averaging

A useful intuition is that all trees vote on the class. More precisely, scikit-learn's `RandomForestClassifier` averages the class probabilities predicted by its trees and selects the class with the highest average probability.

Hard majority voting and probability averaging are not necessarily identical. If trees produce pure leaves with a probability of one for their predictions, the two interpretations agree.

### `RandomForestClassifier` interface

```python
from sklearn.ensemble import RandomForestClassifier

forest = RandomForestClassifier(
    n_estimators=100,
    max_depth=3,
    random_state=42
)

forest.fit(X_train, y_train)
print(forest.predict(X_test))
print(forest.score(X_test, y_test))
```

| Hyperparameter | Meaning |
|---|---|
| `n_estimators` | Number of trees |
| `max_depth` | Maximum depth of each tree |
| `random_state` | Controls reproducible randomness |
| `bootstrap` | Enable bootstrap sampling; default `True` |
| `max_features` | Number/proportion of candidate features considered at a split; classifier default is `"sqrt"` |
| `min_samples_leaf` | Minimum samples permitted in a leaf |
| `n_jobs` | Number of parallel jobs; `-1` uses all available processors |

The forest uses the same `fit()`, `predict()` and `score()` interfaces as the other classifiers.

### Inspecting a forest and its feature importance

```python
importance = forest.feature_importances_
features = X.columns

for feature, score in zip(features, importance):
    print(feature, score)
```

- `forest.feature_importances_`: 1D array of impurity-based importance scores in the original feature order.
- `X.columns`: names in that same order, provided `X` matches the fitted feature matrix.
- `zip(a, b)`: iterator over pairs of corresponding elements of two iterables; it stops at the shorter iterable by default. This avoids hardcoding column positions.
- `forest.estimators_`: list of fitted decision trees, accessible by index, e.g. `forest.estimators_[0]`.

Impurity-based importance measures a feature's contribution to weighted impurity reductions in the fitted trees, aggregated and normalized across the forest. Scores generally sum to one for a forest with meaningful splits (a forest with no splits can have all-zero importances).

If packet count has importance 0.8, this means it receives about 80% of the normalized impurity-based importance. It does **not** mean:

- Packet count alone predicts correctly 80% of the time.
- The forest achieves 80% accuracy.
- The other features are useless.
- Packet count causes the class outcome.

These importances can be unstable with small datasets, misleading for correlated features, and biased toward features with many distinct possible split values. They are not a substitute for evaluation on unseen data.

### Why trees generally do not require scaling

Trees compare values of a single feature against thresholds; they do not calculate distances between vectors with differently scaled features.

```python
bytes <= 139500
kilobytes <= 139.5
```

These conditions are equivalent when converting bytes to decimal kilobytes. A positive monotonic transformation preserves the ordering of feature values, so the same training partitions are generally available to the tree (subject to numerical precision).

Standardization is generally unnecessary for random forests. Applying it correctly is not inherently a scientific error. Fitting it on test data is still inappropriate in a clean evaluation workflow.

### Comparison of the classifiers

| Aspect | k-NN | Decision tree | Random forest |
|---|---|---|---|
| Learning | Store examples, prepare neighbor search | Learn recursive splitting rules | Learn an ensemble of diverse trees |
| Prediction | Nearest-neighbor vote | Follow one root-to-leaf path | Average tree class probabilities |
| Scaling | Generally important | Usually unnecessary | Usually unnecessary |
| Main hyperparameters | `n_neighbors`, `metric`, `weights` | `max_depth`, `criterion`, `min_samples_leaf` | `n_estimators`, `max_depth`, `max_features` |
| Overfitting risk | Small `k`, noisy training examples | Overly specific/deep tree | Complex trees, noisy or unrepresentative data |
| Main intuition | Similar inputs have similar labels | Learn threshold rules | Combine diverse predictors to reduce instability |

---

## 11. Evaluation, generalization and data leakage

### Classification accuracy

$$\text{Accuracy}=\frac{\text{Number of correct predictions}}{\text{Number of evaluated samples}}$$

For the classifiers studied here, `model.score(X, y)` returns accuracy as a float between zero and one.

```python
accuracy = model.score(X_test, y_test)
print(f"Test accuracy: {accuracy:.2%}")
```

With only three test observations, one error changes accuracy by 33.33 percentage points:

| Correct | Accuracy |
|---|---:|
| 0/3 | 0% |
| 1/3 | 33.33% |
| 2/3 | 66.67% |
| 3/3 | 100% |

100% accuracy on three deliberately simple synthetic observations is a successful software demonstration, not strong statistical evidence of reliability.

### Baselines

A baseline provides a reference against which a model is evaluated.

- Uniform random guessing among `C` classes has expected accuracy `1/C`.
- For 20 websites, that is `1/20 = 5%`.
- A majority-class baseline always predicts the most common class in the training data. Its test accuracy equals the proportion of that predicted class in the test set.

Class imbalance can make high accuracy misleading. If 90% of test samples belong to A, a classifier that always predicts A achieves 90% accuracy while correctly classifying none of the B observations.

Stratification preserves proportions; it does not eliminate this issue. Later, we will use class-level evaluation and confusion matrices.

### Data leakage

Data leakage occurs when information that should not be available during training, preprocessing, model selection or prediction improperly influences the model or its evaluation.

#### 1. Target leakage

Including the answer directly (or an almost direct proxy) in the feature matrix.

Example: a dataset contains `destination_domain = github.com` and the target label `GitHub`. If our research objective is to classify using packet sizes and timing, including the domain violates the stated feature constraints. Perfect accuracy could simply reflect reading the answer.

**Networking clarification for the next phase:** HTTPS encrypts HTTP content, but the destination domain can sometimes be visible through DNS or TLS handshake metadata (depending on the protocols and configuration). It is not universally hidden by encryption. Regardless of visibility, we must exclude domain information if the experiment is specifically intended to measure size/timing leakage.

#### 2. Preprocessing leakage

```python
# WRONG: the scaler sees the future test observations.
X_scaled = StandardScaler().fit_transform(X)
# Then split X_scaled into training and test sets.
```

Even though no test labels were used, the test observations influenced the means and variances used during training. Preprocessing has learned from held-out data. This can bias the evaluation; it does not necessarily increase the accuracy in every experiment.

```python
# CORRECT: split first, fit preprocessing on training only.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

A preprocessing transformation fixed independently of the dataset (for example converting bytes to kilobytes) is not the same as learning scaling statistics from the entire dataset.

#### 3. Duplicate or dependent observations

Training and test sets can contain duplicate or near-identical visits, or observations derived from the same original trace. This can make a model appear to generalize when it is actually exploiting repeated information. Keep dependent samples together when appropriate and check for duplication.

#### 4. Temporal leakage and evaluation mismatch

Randomly splitting visits collected close together can hide temporal dependencies. Traffic behavior can depend on time, session state, caching, network conditions and site updates. Evaluating on later, separately collected visits is a stronger test of generalization across time than randomly mixing those visits.

The chronological split must be designed so that training and testing contain the relevant website classes. A random split is not inherently leakage, but it may be too optimistic for the actual research question.

#### 5. Test-set tuning

Repeatedly changing features, hyperparameters or model choices based on final test scores makes the test set part of the development process. Use validation data or cross-validation on training data to select settings, then evaluate on a held-out test set.

### Checklist for suspiciously high accuracy

If a researcher reports 99% accuracy on 1,000 visits across 20 websites, do not accept or reject the number immediately. Investigate:

- Were labels and feature rows correctly aligned?
- Are all features allowed by the research objective and observer assumptions?
- Was preprocessing fitted only on training data?
- Are training and test observations independent enough for the intended claim?
- Are there duplicates or near-duplicates across the split?
- Are class counts balanced, and how does each class perform?
- Is there a suitable baseline?
- Is the test set large enough, and are results stable across independent splits or collection sessions?
- Was the final test set kept separate from hyperparameter tuning?
- Do the experimental conditions reflect the scenario under study, or only a narrowly controlled setting?

Cross-validation, confusion matrices and rigorous time-based evaluation will be studied in detail in Phase 4. They are not yet completed practical skills.

---

## 12. Phase 1 experimental results

### Setup

- Synthetic dataset: six visits, three websites, two visits per website.
- Features: packet count, total bytes and duration.
- Stratified 50/50 split, `random_state=42`, `shuffle=True`.
- Training set: three samples, one per website.
- Test set: three samples, one per website.
- k-NN: `n_neighbors=1`, uniform weights, Euclidean distance.
- Decision tree: Gini criterion, `max_depth=3`, seed 42.
- Random forest: 100 trees, `max_depth=3`, seed 42.

All classifiers used the same split for a controlled demonstration. The raw and standardized k-NN runs used separate fitted estimators; tree-based classifiers used raw features.

### Recorded results

These results were obtained from the terminal output in Phase 1, not independently rerun for this reference.

| Model | Training accuracy | Test accuracy |
|---|---:|---:|
| Unscaled k-NN | 100% | 100% |
| Standardized k-NN | 100% | 100% |
| Decision tree | 100% | 100% |
| Random forest | 100% | 100% |

Test predictions for all four models: `['Wikipedia', 'YouTube', 'GitHub']`, matching the true test labels in that order.

### Learned StandardScaler statistics

| Feature | Mean | Scale |
|---|---:|---:|
| Packets | 318.3333 | 193.0602 |
| Bytes | 329666.6667 | 272727.377 |
| Duration | 2.6 | 1.23288 |

The large numerical differences between feature scales illustrate the motivation for standardization.

### Random forest feature importance

| Feature | Importance |
|---|---:|
| Packets | 0.352941 (35.29%) |
| Bytes | 0.364706 (36.47%) |
| Duration | 0.282353 (28.24%) |

We cannot conclude that bytes are genuinely more informative than the other features. The forest has only three original training observations, and all features separate the simple synthetic classes relatively well.

### Valid conclusion

The exercises verify that the data preparation, fitting, prediction, preprocessing, visualization and evaluation interfaces work as intended. They do not establish that website fingerprinting works on real encrypted traces, that one classifier is better, or that scaling is unnecessary.

---

## 13. Mistakes

### Personal mistakes to avoid repeating

These are the specific conceptual traps identified during the Phase 1 quizzes and code reviews:

1. A DataFrame's rows share structure but are not necessarily statistically correlated. A Series is not limited to a DataFrame column.
2. `groupby()` does not reduce a dataset by itself. An aggregation such as `.mean()` reduces the values per group; the result is one indexed Series, not two Series.
3. Do not confuse number of packets with individual packet sizes when explaining standard deviation.
4. The `train_test_split()` return order is `X_train, X_test, y_train, y_test`. Matching dimensions are not proof of correct label alignment.
5. `random_state` does not enable randomness or make every run different: an integer seed allows repeated splits to be reproduced.
6. Packet count is a feature; `n_neighbors` is a hyperparameter; scaler statistics are learned parameters.
7. A tied k-NN vote is not necessarily resolved randomly. Using all three differently labeled training samples with uniform voting removes the model's discrimination.
8. Standardization puts features on comparable scales but does not guarantee equal predictive usefulness. Never fit a new scaler to the test set or to a new individual observation.
9. Gini measures how mixed class labels are, not how scattered numerical features are.
10. Random forests need diverse trees whose errors are not perfectly correlated. Merely increasing the number of identical trees does not improve predictions.
11. A feature importance score of 0.8 is not 80% prediction accuracy.
12. Standardizing the complete dataset before splitting is a leakage problem even when no test labels were accessed. Unnecessary scaling of random forests is not the primary issue.
13. High overall accuracy alone is insufficient. Check class imbalance, leakage, independence, sample size, baselines and whether the evaluation matches the research objective.
14. A destination domain is not necessarily hidden by HTTPS. If the research question is about size/timing metadata, explicitly exclude direct identity information even if it is observable.

---

## 14. Documentation

### Official documentation

Use documentation to check a function's inputs, defaults, output types, side effects and small examples before implementing unfamiliar interfaces.

- [Python virtual environments](https://docs.python.org/3/library/venv.html)
- [pip commands](https://pip.pypa.io/en/stable/cli/)
- [10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html)
- [pandas groupby guide](https://pandas.pydata.org/docs/user_guide/groupby.html)
- [NumPy beginner's guide](https://numpy.org/doc/stable/user/absolute_beginners.html)
- [Matplotlib quick start](https://matplotlib.org/stable/users/explain/quick_start.html)
- [train_test_split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html)
- [KNeighborsClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)
- [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)
- [RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [plot_tree](https://scikit-learn.org/stable/modules/generated/sklearn.tree.plot_tree.html)


