"""
Created on Mon Aug  4 12:56:32 2025
"""
import numpy as np
import pandas as pd
df = pd.read_csv("C:\\Users\\ASUS\\OneDrive\\Desktop\\19_June_2025\\shopping_data.csv")
df

df.head()

X = df.iloc[:,3:]

import matplotlib.pyplot as plt
plt.scatter(X.iloc[:,0:1],X.iloc[:,1:2])
plt.show()

#==================================================
# AGGLOMERATIVE CLUSTERING
#==================================================
from sklearn.cluster import AgglomerativeClustering
agg_cluster = AgglomerativeClustering(n_clusters=5,linkage='single')
df["single"] = agg_cluster.fit_predict(X)

agg_cluster = AgglomerativeClustering(n_clusters=5,linkage='complete')
df["complete"] = agg_cluster.fit_predict(X)

agg_cluster = AgglomerativeClustering(n_clusters=5,linkage='average')
df["average"] = agg_cluster.fit_predict(X)

agg_cluster = AgglomerativeClustering(n_clusters=5,linkage='ward')
df["ward"] = agg_cluster.fit_predict(X)

#==================================================
# cluster formation -single- Rejected
import matplotlib.pyplot as plt
plt.scatter(X.iloc[:,0], X.iloc[:,1], c=df["single"], cmap='rainbow')  
plt.show()

from sklearn.metrics import silhouette_score
score=silhouette_score(X,df["single"])
print("single linkage score:", np.round(score,3))

#==================================================
# cluster formation -complete-good 
import matplotlib.pyplot as plt
plt.scatter(X.iloc[:,0], X.iloc[:,1], c=df["complete"], cmap='rainbow')  
plt.show()

from sklearn.metrics import silhouette_score
score=silhouette_score(X,df["complete"])
print("complete linkage score:", np.round(score,3))

#==================================================
# cluster formation -average-good 
import matplotlib.pyplot as plt
plt.scatter(X.iloc[:,0], X.iloc[:,1], c=df["average"], cmap='rainbow')  
plt.show()

from sklearn.metrics import silhouette_score
score=silhouette_score(X,df["average"])
print("average linkage score:", np.round(score,3))

#==================================================
# cluster formation -average-good 
import matplotlib.pyplot as plt
plt.scatter(X.iloc[:,0], X.iloc[:,1], c=df["ward"], cmap='rainbow')  
plt.show()

from sklearn.metrics import silhouette_score
score=silhouette_score(X,df["ward"])
print("ward linkage score:", np.round(score,3))

#==================================================


#==================================================
# KMEANS CLUSTERING
#==================================================
from sklearn.cluster import KMeans
k_cluster = KMeans(n_clusters=5)

df["K_5"] = k_cluster.fit_predict(X)

import matplotlib.pyplot as plt
plt.scatter(X.iloc[:,0], X.iloc[:,1], c=df["K_5"], cmap='rainbow')  
plt.show()

from sklearn.metrics import silhouette_score
score=silhouette_score(X,df["K_5"])
print("kmeans score:", np.round(score,3))



scores = []

for i in range(2,11,1):
    k_cluster = KMeans(n_clusters=i)
    df["K_5"] = k_cluster.fit_predict(X)
    scores.append(silhouette_score(X,df["K_5"]))
    
import matplotlib.pyplot as plt
plt.scatter(range(2,11,1),scores)    
plt.plot(range(2,11,1),scores,color='red')
plt.show()
 
    















