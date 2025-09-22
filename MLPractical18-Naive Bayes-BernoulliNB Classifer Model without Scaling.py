import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

dataset = pd.read_csv(r"C:\Users\VARMA\Documents\ML\1st, 2nd July - logistic, pca\2.LOGISTIC REGRESSION CODE\logit classification.csv")

X = dataset.iloc[:, [2,3]].values
y = dataset.iloc[:, -1].values

# Splitting the dataset into the Training set and Test set
from sklearn.model_selection import train_test_split
#for this observation let me selcted as 100 observaion for test set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.20,random_state=0)

'''#without scaling so commenting this part
# Feature Scaling with normalization
from sklearn.preprocessing import Normalizer
sc = Normalizer() 
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)
'''

#Build Naive bayes model

from sklearn.naive_bayes import BernoulliNB
classifier = BernoulliNB()
classifier.fit(X_train, y_train)

#predicting the test set results
y_pred = classifier.predict(X_test)

# Making the Confusion Matrix
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)
print(cm)

# This is to get the Models Accuracy 
from sklearn.metrics import accuracy_score 
ac = accuracy_score(y_test, y_pred)
print(ac) 
#accuracy = 72.5% if we used normalizer scaler but if we use standard scaler acc=82.5%
#without scaling acc=72.5% -- 


# This is to get the Classification Report
from sklearn.metrics import classification_report
cr = classification_report(y_test, y_pred)
cr