# I will try to find a linear model by using only numpy
import numpy as np
from math import *
import matplotlib.pyplot as plt
import pandas as pd

df= pd.read_csv("turkiye_araba_price_simple.csv")
X = df[["year", "fuel_cat", "trans_cat"]].to_numpy()  
y = df["price"].to_numpy()  
                        
'''
 fuel_cat (yakıt türü)
Bu sütunda 0, 1, 2, 3 gibi kodlar olur. Muhtemelen:
0 → Benzin (Petrol/Gasoline)
1 → Dizel (Diesel)
2 → LPG / Hybrid / Elektrik (dataset’e bağlı, genelde üçüncü kategori bu olur)
3 → (varsa başka bir yakıt türü)
 trans_cat (vites türü)
Bunda genelde 0 ve 1 vardır:
0 → Manuel
1 → Otomatik
(bazen 2 olursa, o da yarı otomatik / CVT olabiliyor)
'''


X = (X - X.mean(axis=0)) / X.std(axis=0)
X_test=X[80:]
y_test=y[80:]
X=X[:80]
y=y[:80]
print("X shape:", X.shape)
print("y shape:", y.shape)
print("İlk 5 X:", X[:5])
print("İlk 5 y:", y[:5])

w=np.ones(X.shape[1])
b=1

 # Now we will set required tools.

def linear_model(x,w,b):
    return np.dot(x,w)+b


def Error(X,w,b,y):
    loss_all=0
    for i,x in enumerate(X):
        lossx = (y[i]-linear_model(x,w,b))**2
        loss_all+=lossx
    loss_all_squared = loss_all
    return loss_all_squared/len(X)
    


def Gradient_w(X,w,b,y):
    sum_all=np.zeros_like(w)
    for i,x in enumerate(X):
        sumx=2*x*(linear_model(x,w,b)-y[i])/len(X)
        sum_all+=sumx
    return sum_all
    
def Gradient_b(X,w,b,y):
    sum_all=0
    for i,x in enumerate(X):
        sumx=2*(linear_model(x,w,b)-y[i])/len(X)
        sum_all+=sumx
    return sum_all
    
def Gradient_Descent(X,w,b,y,Gradient_w,Gradient_b,alpha=0.01):
    w-= alpha*Gradient_w(X,w,b,y)
    b-= alpha*Gradient_b(X,w,b,y)
    return w,b
def Train(X,w,b,y,epochs=1000,alpha=0.01):
    w=np.ones(X.shape[1])
    b=1
    l=[]
    for i in range(epochs):
        w,b=Gradient_Descent(X,w,b,y,Gradient_w,Gradient_b,alpha=0.01)
        l.append(Error(X,w,b,y))
        if i % 50 ==0:
            print(f"{i} epochs and {Error(X,w,b,y)} loss")
    return w,b,l
w, b, losses = Train(X,w,b,y,epochs=1000,alpha=0.1)

print("Son w:", w)
print("Son b:", b)
print("Son loss:", losses[-1])
print("Tahmin:", linear_model(np.array([1980,1,1]), w, b))
numbers=[x+1 for x in range(len(losses))]

#y_pred = [linear_model(x, w, b) for x in X_test]
err=Error(X_test,w,b,y_test)
print(err)

plt.plot(numbers, losses, label="Loss vs iteration")
plt.title("Linear Regression")
plt.xlabel("epochs")
plt.ylabel("loss")
plt.legend()
plt.show()
