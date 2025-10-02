# I will try to find a linear model by using only numpy
import numpy as np
from math import *
import matplotlib.pyplot as plt
X= np.array([[1],[2],[3],[4]]) #features and examples
y= np.array([2,4,6,8]) #labels, 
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
print("Tahmin (x=5):", linear_model(np.array([5]), w, b))
numbers=[x+1 for x in range(len(losses))]

plt.plot(numbers, losses, label="Loss vs iteration")
plt.title("Linear Regression")
plt.xlabel("epochs")
plt.ylabel("loss")
plt.legend()
plt.show()
