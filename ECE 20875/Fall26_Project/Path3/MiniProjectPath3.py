#MiniProjectPath3
import numpy as np
import matplotlib.pyplot as plt
# Import datasets, classifiers and performance metrics
from sklearn import datasets, svm, metrics
from sklearn.model_selection import train_test_split
#import models
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
from sklearn.decomposition import KernelPCA


rng = np.random.RandomState(1)
digits = datasets.load_digits()
images = digits.images
labels = digits.target

#Get our training data
X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.6, shuffle=False)

def dataset_searcher(number_list,images,labels):
  mask = np.isin(labels, number_list)
  return images[mask], labels[mask]

def print_numbers(images,labels):
  #insert code that when given images and labels (of numpy arrays)
  #the code will plot the images and their labels in the title.
  fig, axes = plt.subplots(1, len(images), figsize=(2 * len(images), 2.5), squeeze=False)
  for ax, image, label in zip(axes[0], images, labels):
    ax.imshow(image, cmap=plt.cm.gray_r, interpolation="nearest")
    ax.set_title("Label: " + str(label))
    ax.axis("off")
  plt.tight_layout()
  plt.show()

class_numbers = [2,0,8,7,5]
#Part 1
class_number_images , class_number_labels = dataset_searcher(class_numbers, images, labels)
#Part 2
print_numbers(class_number_images , class_number_labels )


model_1 = GaussianNB()

#however, before we fit the model we need to change the 8x8 image data into 1 dimension
# so instead of having the Xtrain data beign of shape 718 (718 images) by 8 by 8
# the new shape would be 718 by 64
X_train_reshaped = X_train.reshape(X_train.shape[0], -1)

#Now we can fit the model
model_1.fit(X_train_reshaped, y_train)
#Part 3 Calculate model1_results using model_1.predict()
model1_results = model_1.predict('''What should go in here? Hint, look at documentation and some reshaping may need to be done''')


def OverallAccuracy(results, actual_values):
  return np.mean(results == actual_values)


# Part 4
Model1_Overall_Accuracy = OverallAccuracy(model1_results, y_test)
print("The overall results of the Gaussian model is " + str(Model1_Overall_Accuracy))


#Part 5
allnumbers = [0,1,2,3,4,5,6,7,8,9]
allnumbers_images, allnumbers_labels = dataset_searcher(allnumbers, images, labels)
allnumbers_results = model_1.predict(allnumbers_images.reshape(allnumber
s_images.shape[0], -1))
print_numbers(allnumbers_images, allnumbers_results)


#Part 6
#Repeat for K Nearest Neighbors
X_test_reshaped = X_test.reshape(X_test.shape[0], -1)
modexamples = [np.where(allnumbers_labels == digit)[0][0] for digit in range(10)]
modeximages = allnumbers_images[modexamples]
modexfeatures = modeximages.reshape(len(modeximages), -1)
model_2 = KNeighborsClassifier(n_neighbors=10)
model_2.fit(X_train_reshaped, y_train)
model2_results = model_2.predict(X_test_reshaped)
print("KNN accuracy:", OverallAccuracy(model2_results, y_test))
mod2examples = model_2.predict(modexfeatures)
print_numbers(modeximages, mod2examples)

#Repeat for the MLP Classifier
model_3 = MLPClassifier(random_state=0)
model_3.fit(X_train_reshaped, y_train)
model3_results = model_3.predict(X_test.reshape(X_test.shape[0],
-1))
Model3_Overall_Accuracy = OverallAccuracy(model3_results, y_test)
print("The overall results of the MLP model is " + str(Model3_Ove
rall_Accuracy))
allnumbers_images, allnumbers_labels = dataset_searcher(allnumber
s, images, labels)
model3_allnumbers_results = model_3.predict(allnumbers_images.reshape(allnumbers_images.shape[0], -1))
print_numbers(allnumbers_images, model3_allnumbers_results)


#Part 8
#Poisoning
# Code for generating poison data. There is nothing to change here.
noise_scale = 10.0
poison = rng.normal(scale=noise_scale, size=X_train.shape)

X_train_poison = X_train + poison


#Part 9-11
#Determine the performance of the 3 models but with the poisoned training data X_train_poison and y_train instead of X_train and y_train
model_1_poison = GaussianNB()
model_1_poison.fit(X_train_poison_reshaped, y_train)
model1_poison_results = model_1_poison.predict(X_test_reshaped)
print("The poisoned accuracy of the Gaussian model is " + str(OverallAccuracy(model1_poison_results, y_test)))

model_2_poison = KNeighborsClassifier(n_neighbors=10)
model_2_poison.fit(X_train_poison_reshaped, y_train)
model2_poison_results = model_2_poison.predict(X_test_reshaped)
print("The poisoned accuracy of the KNN model is " + str(OverallAccuracy(model2_poison_results, y_test)))

model_3_poison = MLPClassifier(random_state=0)
model_3_poison.fit(X_train_poison_reshaped, y_train)
model3_poison_results = model_3_poison.predict(X_test_reshaped)
print("The poisoned accuracy of the MLP model is " + str(OverallAccuracy(model3_poison_results, y_test)))

#Part 12-13
#Denoise the poisoned training data, X_train_poison. 
#hint --> Suggest using KernelPCA method from sklearn library, for denoising the data. 
#When fitting the KernelPCA method, the input image of size 8x8 should be reshaped into 1 dimension
#So instead of using the X_train_poison data of shape 718 (718 images) by 8 by 8, the new shape would be 718 by 64

poison_flat = X_train_poison.reshape(X_train_poison.shape[0], -1)
kpca = KernelPCA(n_components=64, kernel="rbf", gamma=1e-4, alpha=5e-3, fit_inverse_transform=True, random_state=0)
#project onto the strongest components, then map back to 64 pixels
denoised_flat = kpca.inverse_transform(kpca.fit_transform(poison_flat))
#reshape back to 8x8 images
X_train_denoised = denoised_flat.reshape(X_train_poison.shape)


#Part 14-15
#Determine the 3 models performance but with the denoised training data, X_train_denoised and y_train instead of X_train_poison and y_train
#Explain how the model performances changed after the denoising process.
newtrain = X_train_denoised.reshape(X_train_denoised.shape[0], -1)
teststuff = X_test.reshape(X_test.shape[0], -1)
model1new = GaussianNB()
model1new.fit(newtrain, y_train)
answers1 = model1new.predict(teststuff)
acc1 = OverallAccuracy(answers1, y_test)
print("Denoised Gaussian NB accuracy:", acc1)
pics1 = model1new.predict(modexfeatures)
print_numbers(modeximages, pics1)
model2new = KNeighborsClassifier(n_neighbors=10)
model2new.fit(newtrain, y_train)
answers2 = model2new.predict(teststuff)
acc2 = OverallAccuracy(answers2, y_test)
print("knn after denoising:", acc2)
pics2 = model2new.predict(modexfeatures)
print_numbers(modeximages, pics2)
model3new = MLPClassifier(random_state=0)
model3new.fit(newtrain, y_train)
answers3 = model3new.predict(teststuff)
acc3 = OverallAccuracy(answers3, y_test)
print("mlp after denoising:", acc3)
pics3 = model3new.predict(modexfeatures)
print_numbers(modeximages, pics3)

#Part 16
#AI-assisted investigation
