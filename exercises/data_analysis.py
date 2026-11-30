import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt

df = pd.read_csv('exercises/visits.csv')
print(df.head(3))
print(df.shape)
print(df.dtypes)

mean = np.mean(df['packets'])
std = np.std(df['packets'])

filtered_df = df[df['packets'] > 200]
print(filtered_df)

df['avg_packet_size'] = df['bytes'] / df['packets']
print(df.groupby('website')['packets'].mean())

np_packets = df['packets'].to_numpy()
means = np.mean(np_packets)
print(means)

websites = df['website'].unique()
for website in websites:
    f_df = df[df['website'] == website]
    plt.scatter(f_df['packets'], f_df['bytes'], label=website)

plt.xlabel("Number Of packets")
plt.ylabel("Number of bytes")
plt.legend()
plt.show()



