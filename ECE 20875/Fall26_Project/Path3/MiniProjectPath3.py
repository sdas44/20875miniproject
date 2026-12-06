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

def print_numbers(images,labels,title="Digit examples",filename=None):
  fig, axes = plt.subplots(1, len(images), figsize=(2 * len(images), 2.5), squeeze=False)
  for ax, image, label in zip(axes[0], images, labels):
    ax.imshow(image, cmap=plt.cm.gray_r, interpolation="nearest")
    ax.set_title("Label: " + str(label))
    ax.axis("off")
  fig.suptitle(title)
  plt.tight_layout()
  if filename is not None:
    fig.savefig(filename, dpi=200, bbox_inches="tight")
  plt.show()
  plt.close(fig)

class_numbers = [2,0,8,7,5]
#Part 1
class_number_images , class_number_labels = dataset_searcher(class_numbers, images, labels)
#Part 2
class_examples = [np.where(class_number_labels == digit)[0][0] for digit in class_numbers]
print_numbers(class_number_images[class_examples], class_number_labels[class_examples],
              "Example digits: actual labels", "digit_examples.png")


model_1 = GaussianNB()

#however, before we fit the model we need to change the 8x8 image data into 1 dimension
# so instead of having the Xtrain data beign of shape 718 (718 images) by 8 by 8
# the new shape would be 718 by 64
X_train_reshaped = X_train.reshape(X_train.shape[0], -1)
X_test_reshaped = X_test.reshape(X_test.shape[0], -1)

#Now we can fit the model
model_1.fit(X_train_reshaped, y_train)
#Part 3 Calculate model1_results using model_1.predict()
model1_results = model_1.predict(X_test_reshaped)


def OverallAccuracy(results, actual_values):
  return np.mean(results == actual_values)


# Part 4
Model1_Overall_Accuracy = OverallAccuracy(model1_results, y_test)
print("The overall results of the Gaussian model is " + str(Model1_Overall_Accuracy))


#Part 5
allnumbers = [0,1,2,3,4,5,6,7,8,9]
# Use one held-out test image of each digit for every model's examples.
allnumbers_images, allnumbers_labels = dataset_searcher(allnumbers, X_test, y_test)
modexamples = [np.where(allnumbers_labels == digit)[0][0] for digit in allnumbers]
modeximages = allnumbers_images[modexamples]
modexfeatures = modeximages.reshape(len(modeximages), -1)
allnumbers_results = model_1.predict(modexfeatures)
print_numbers(modeximages, allnumbers_results,
              "Gaussian NB, clean training: predicted labels", "clean_gaussian.png")


#Part 6
#Repeat for K Nearest Neighbors
model_2 = KNeighborsClassifier(n_neighbors=10)
model_2.fit(X_train_reshaped, y_train)
model2_results = model_2.predict(X_test_reshaped)
print("KNN accuracy:", OverallAccuracy(model2_results, y_test))
mod2examples = model_2.predict(modexfeatures)
print_numbers(modeximages, mod2examples,
              "KNN, clean training: predicted labels", "clean_knn.png")

#Repeat for the MLP Classifier
model_3 = MLPClassifier(random_state=0, max_iter=1000)
model_3.fit(X_train_reshaped, y_train)
model3_results = model_3.predict(X_test_reshaped)
Model3_Overall_Accuracy = OverallAccuracy(model3_results, y_test)
print("The overall results of the MLP model is " + str(Model3_Overall_Accuracy))
model3_allnumbers_results = model_3.predict(modexfeatures)
print_numbers(modeximages, model3_allnumbers_results,
              "MLP, clean training: predicted labels", "clean_mlp.png")


#Part 8
#Poisoning
# Code for generating poison data. There is nothing to change here.
noise_scale = 10.0
poison = rng.normal(scale=noise_scale, size=X_train.shape)

X_train_poison = X_train + poison


#Part 9-11
#Determine the performance of the 3 models but with the poisoned training data X_train_poison and y_train instead of X_train and y_train
X_train_poison_reshaped = X_train_poison.reshape(X_train_poison.shape[0], -1)
model_1_poison = GaussianNB()
model_1_poison.fit(X_train_poison_reshaped, y_train)
model1_poison_results = model_1_poison.predict(X_test_reshaped)
print("The poisoned accuracy of the Gaussian model is " + str(OverallAccuracy(model1_poison_results, y_test)))
poisonpics1 = model_1_poison.predict(modexfeatures)
print_numbers(modeximages, poisonpics1,
              "Gaussian NB, poisoned training: predicted labels", "poisoned_gaussian.png")

model_2_poison = KNeighborsClassifier(n_neighbors=10)
model_2_poison.fit(X_train_poison_reshaped, y_train)
model2_poison_results = model_2_poison.predict(X_test_reshaped)
print("The poisoned accuracy of the KNN model is " + str(OverallAccuracy(model2_poison_results, y_test)))
poisonpics2 = model_2_poison.predict(modexfeatures)
print_numbers(modeximages, poisonpics2,
              "KNN, poisoned training: predicted labels", "poisoned_knn.png")

model_3_poison = MLPClassifier(random_state=0, max_iter=1000)
model_3_poison.fit(X_train_poison_reshaped, y_train)
model3_poison_results = model_3_poison.predict(X_test_reshaped)
print("The poisoned accuracy of the MLP model is " + str(OverallAccuracy(model3_poison_results, y_test)))
poisonpics3 = model_3_poison.predict(modexfeatures)
print_numbers(modeximages, poisonpics3,
              "MLP, poisoned training: predicted labels", "poisoned_mlp.png")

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
print_numbers(modeximages, pics1,
              "Gaussian NB, denoised training: predicted labels", "denoised_gaussian.png")
model2new = KNeighborsClassifier(n_neighbors=10)
model2new.fit(newtrain, y_train)
answers2 = model2new.predict(teststuff)
acc2 = OverallAccuracy(answers2, y_test)
print("knn after denoising:", acc2)
pics2 = model2new.predict(modexfeatures)
print_numbers(modeximages, pics2,
              "KNN, denoised training: predicted labels", "denoised_knn.png")
model3new = MLPClassifier(random_state=0, max_iter=1000)
model3new.fit(newtrain, y_train)
answers3 = model3new.predict(teststuff)
acc3 = OverallAccuracy(answers3, y_test)
print("mlp after denoising:", acc3)
pics3 = model3new.predict(modexfeatures)
print_numbers(modeximages, pics3,
              "MLP, denoised training: predicted labels", "denoised_mlp.png")

#Part 16
#AI-assisted investigation
# Question: Which digits lose the most accuracy after poisoning,
# and does denoising help those digits?
res = [
    ("Gaussian", model1_results, model1_poison_results, answers1),
    ("KNN", model2_results, model2_poison_results, answers2),
    ("MLP", model3_results, model3_poison_results, answers3)
]

for name, clean, bad, fixed in res:
    cleanacc = []
    badacc = []
    fixedacc = []
    counts = []

    print("\n" + name)
    print("Digit | Clean | Poisoned | Denoised")

    for digit in range(10):
        rows = y_test == digit
        counts.append(np.sum(rows))

        cleanacc.append(OverallAccuracy(clean[rows], y_test[rows]))
        badacc.append(OverallAccuracy(bad[rows], y_test[rows]))
        fixedacc.append(OverallAccuracy(fixed[rows], y_test[rows]))

        print(
            digit,
            round(cleanacc[-1], 3),
            round(badacc[-1], 3),
            round(fixedacc[-1], 3)
        )

    # check 1: grouping by digit should count every test image once
    assert sum(counts) == len(y_test)
    print("Check 1 passed:", sum(counts),
          "grouped images out of", len(y_test), "test images")

    # check 2: weighted digit accuracies should match overall accuracy
    for scores, predictions, condition in [
        (cleanacc, clean, "clean"),
        (badacc, bad, "poisoned"),
        (fixedacc, fixed, "denoised")
    ]:
        combined = np.average(scores, weights=counts)
        overall = metrics.accuracy_score(y_test, predictions)

        assert np.isclose(combined, overall)
        print("Check 2 passed for", condition,
              "- weighted:", combined, "overall:", overall)

    # find which digit had the biggest accuracy drop
    drops = np.array(cleanacc) - np.array(badacc)
    worst = int(np.argmax(drops))

    print("Digit with biggest drop:", worst)
    print("Clean accuracy:", cleanacc[worst])
    print("Poisoned accuracy:", badacc[worst])
    print("Denoised accuracy:", fixedacc[worst])

    plt.figure(figsize=(8, 5))
    plt.plot(range(10), cleanacc, "o-", label="Clean")
    plt.plot(range(10), badacc, "o-", label="Poisoned")
    plt.plot(range(10), fixedacc, "o-", label="Denoised")
    plt.xticks(range(10))
    plt.ylim(0, 1.05)
    plt.xlabel("Actual digit")
    plt.ylabel("Test accuracy")
    plt.title(name + " accuracy for each digit")
    plt.legend()
    plt.tight_layout()
    plt.savefig("part16_" + name + ".png", dpi=200)
    plt.show()
    plt.close()
