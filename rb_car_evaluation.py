"""Rule-based AI assessment: Car Evaluation dataset."""


from pathlib import Path #imports Path, it helps python locate the files and folders on the computer
import json #imports JSON, it allows us to save the result in a full structured form

import numpy as np #imports NumPY, its for mathematical calculatio and it works with arrays
import pandas as pd #imports Pandas to read, organize and to analyze data inside a table
import matplotlib.pyplot as plt #imports Matplotlib, use to create graphs and charts

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score #imports a function that divides the dataset intro training and testing data
from sklearn.preprocessing import OrdinalEncoder #converts text categories example: low, medium, and high
from sklearn.tree import DecisionTreeClassifier, _tree #creates a decision tree model that knows how to classify cars. #provides access to the internal structure of the decision tree to be able to extract rules
from sklearn.pipeline import Pipeline #combines multiple machine-learning steps
from sklearn.dummy import DummyClassifier #creates a simple baseline model to compare to the actual model
from sklearn.metrics import (
#accuracy_score - calculates the predictions
#precision_recall_fscore_support - calculates precision, recall, F1-score, and support
#classification_report - creates a detailed report of the classification performance
#confusion_matrix - it shows incorrect and correct predictions
    accuracy_score, precision_recall_fscore_support, 
    classification_report, confusion_matrix
)
# 1. Configuration
BASE_DIR = Path(__file__).resolve().parent #finds the folder where the Python script is save
OUTPUT_DIR = BASE_DIR / "outputs" #create a path for a folder named "outputs" in this folder the result will be in it
OUTPUT_DIR.mkdir(exist_ok=True) #create the output folder if it doesn't exists yet
DATA_FILE = BASE_DIR / "car_evaluation(1).csv" #it tells the py where you can find the dataset

COLUMNS = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"] #names to the seven columns in the dataset
FEATURES = COLUMNS[:-1] #it selects all the columns except the last one. 6 inputs that is use to evaluate cars
LABELS = ["unacc", "acc", "good", "vgood"] #these are list of 4 possible car evaluation results or outcomes
#unacc= Unacceptable
#acc= Acceptable
#good= Good
#vgood= Very Good

#This tells the system the correct order of categories before converting it into numbers
CATEGORY_ORDER = [
    ["low", "med", "high", "vhigh"], #Buying price: low, medium, high and very high
    ["low", "med", "high", "vhigh"], #Maintenance: low, medium, high, and very high
    ["2", "3", "4", "5more"], #Doors: 2, 3, 4, 5, or more
    ["2", "4", "more"], #Persons: 2, 4, or more
    ["small", "med", "big"], #Luggage boot: small, medium, and big
    ["low", "med", "high"], #Safety: low, medium, and high
]
RANDOM_STATE = 42 #sets a fixed random number for the program to produce reproducible result or outcomes
TEST_SIZE = 0.30 #it reserves 30% of the dataset testing while the 70% is use for training

#2. Load and inspect
if not DATA_FILE.exists(): #checks if the CSV file is inside the expected folder
    raise FileNotFoundError( #displays an error if the system is not able to find the dataset
        f"Dataset not found: {DATA_FILE.name}. Keep the CSV in the same folder as this script." #shows a message that explains which file is missing and its proper place
    )

#DATA_FILE - file
#header=None - the file doesn't have a column heading
#name=COLUMNS - column names that defined earlier
df = pd.read_csv(DATA_FILE, header=None, names=COLUMNS) #
if df.isnull().any().any(): #it checks if any cells are empty
    raise ValueError("The dataset contains missing values. Inspect and clean them before training.") #it stops the program if there is a missing values

X = df[FEATURES].astype(str) #stores the 6 car information
y = df["class"].astype(str) #stores the correct car evaluation result

# 3. Split before fitting
X_train, X_test, y_train, y_test = train_test_split( #divides the dataset into training and testing groups. # x - car information # y - car evaluation labels
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y #makes sure that the different car evaluation are proportionally represented
)

encoder = OrdinalEncoder( #encoder that changes text into numbers
    categories=CATEGORY_ORDER, #category order that is defined earlier
    handle_unknown="use_encoded_value", #tells the system how to handle a category
    unknown_value=-1 # it converts an unknown category into -1 intead of having an error
)
X_train_encoded = encoder.fit_transform(X_train) #it learns the category information from training data. #converts the training data into numbers
X_test_encoded = encoder.transform(X_test) #converns  the testing data by the same encoder

#decision tree - checks information about a car then follows different branches until it reaches the result
#criterion="entropy" - uses entropy to measure how well the tree separates different car 
#random_states=RANDOM_STATE - keeps the model's random behaviour
model = DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE)
model.fit(X_train_encoded, y_train) #trains th emodel using the encoded car information

# 4. Extract IF-THEN rules
tree = model.tree_ #access the internal structure of the Decision Tree
rules = [] #empty list where the extracted rules willl be storesd


def extract_rules(node, path): #node - current position of the Decision Tree #path - conditions followed to reach the position
    """Collect every root-to-leaf path as (conditions, predicted class)."""
    if tree.feature[node] != _tree.TREE_UNDEFINED: #if the decision is node the program continues checking condition and if not the program has reaches the lead node
        feature_index = tree.feature[node] #gets the number that represents the feature is being checked
        threshold = float(tree.threshold[node]) #gets the numerical value use to divide the Decision Tree
        extract_rules(tree.children_left[node], path + [(feature_index, "<=", threshold)]) #follows the left branc of the Decision Tree #adds a condition that says feature must be less than or equal
        extract_rules(tree.children_right[node], path + [(feature_index, ">", threshold)]) #follows the right branch #adds a condition that says feature must be greater
    else:
        predicted_class = model.classes_[int(np.argmax(tree.value[node][0]))] #identifies which car evaluation class Decision tree predicts at its current situation
        rules.append((path, str(predicted_class))) #adds the condition and predicted class to the rules list


extract_rules(0, []) #starts extracting rules from the root which is node 0


def rule_matches(encoded_row, conditions): #encoded_row=numerical information #conditions=must be satisfied
    for feature_index, operator, threshold in conditions: #loops through every condition
        value = encoded_row[feature_index] #gets the value of the car feature
        if operator == "<=" and not value <= threshold: #checks whether the operator is equal or less than to the threshold
            return False #car doesn't satisfy the rule
        if operator == ">" and not value > threshold: #checks whether the operator is greter than the threshold
            return False #the rule doesn't match the car
    return True #aall conditions are checked and none failed, the function returns True


def forward_chaining(encoded_row): #creates a function called forward chaining
    for conditions, conclusion in rules: #conditions=requirement of the rule #conclusion=predicted car evaluation
        if rule_matches(encoded_row, conditions): #calls the function to see if the car satisfies the rule
            return conclusion #if a matching rule is found it returns the predicted class
    return None #no conlusion found


def backward_chaining(encoded_row, goal): #encoded row=information of the car #goal=class i want to prove
    for conditions, conclusion in rules: #checks every rule
        if conclusion == goal and rule_matches(encoded_row, conditions): #Checks 2 things: 1. Rule's conlusion match the goal 2. Car satisfy all the conditions of that rule
            return True #if the system finds a rule that supports the goal then it returns True
    return False #if no matching rule can prove the goal then it returns False


forward_predictions = [forward_chaining(row) for row in X_test_encoded] #sends every car to the forward chaining function and it stores the predictions in the list
backward_predictions = [ #generates prediction using backward chaining
    next((goal for goal in LABELS if backward_chaining(row, goal)), None) #tries each possible car evaluation class #checks whether the current goal can be proven
    for row in X_test_encoded #checks every car in the testing dataset
]

if None in forward_predictions or None in backward_predictions: #checks if the method failed to provide a prediction
    raise RuntimeError("At least one test record did not match a rule.") #if the prediction is none then the program stops
if forward_predictions != backward_predictions: #compares the prediction from both methods
    raise AssertionError("Forward and backward chaining produced different predictions.") #if different then it will display an error

# 5. Evaluation
forward_accuracy = accuracy_score(y_test, forward_predictions) #contains the forward chaining results
backward_accuracy = accuracy_score(y_test, backward_predictions) #contains the backward chaining results
precision, recall, f1, support = precision_recall_fscore_support( #calculates the 4 important measurements which is: Precision, Recall, F1, Support
    y_test, forward_predictions, labels=LABELS, zero_division=0 #labels=LABELS - makes sure that all 4 classes are included #zero)_division=0 - returns 0 if a metric would involve division by zero
)
macro = precision_recall_fscore_support( #claculates the average precision, recall, F1-score across all 4 classes
    y_test, forward_predictions, labels=LABELS, average="macro", zero_division=0 #each class receives equal importance 
)
weighted = precision_recall_fscore_support( #calculates the average performace while considering how many records belong to each class
    y_test, forward_predictions, labels=LABELS, average="weighted", zero_division=0 #classes with more records have more effect on the result
)
cm = confusion_matrix(y_test, forward_predictions, labels=LABELS) #creates a confusion matrix that compares actual car evaluations with predicted car evaluation

# Majority-class baseline for context.
baseline = DummyClassifier(strategy="most_frequent") #creates a basic model that does not learn complicated decisions
baseline.fit(X_train_encoded, y_train) #trains the baseline model
baseline_accuracy = accuracy_score(y_test, baseline.predict(X_test_encoded)) #predicts the testing data by using the common class

# Five-fold cross-validation uses a Pipeline so the encoder is refitted inside
# each fold, rather than learning category information from validation folds.
cv_pipeline = Pipeline([ #a pipeline combines multiple machine-learning steps into 1 process
    ("encoder", OrdinalEncoder(categories=CATEGORY_ORDER, #converts the car information into numbers
                                handle_unknown="use_encoded_value", unknown_value=-1)),
    ("tree", DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE)), #uses the encoded information to classify the cars
])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE) #divides the dataset into 5 groups
cv_scores = cross_val_score(cv_pipeline, X, y, cv=cv, scoring="accuracy") #evaluates the model using the 5 groups

# 6. Save tables and metrics
per_class = {} #empty dictionary
for i, label in enumerate(LABELS): #loops through the 4 evaluation process
    per_class[label] = { #stores the result 
        "precision": float(precision[i]), #gets the precision
        "recall": float(recall[i]), #gets its recall
        "f1": float(f1[i]), #gets its F1-score
        "support": int(support[i]), #gets the number of testing records
    }

results = { #creates a dictionary to organize all important information
    "dataset_rows": int(len(df)), #total number of records
    "feature_count": int(len(FEATURES)), #number of input features
    "class_distribution": {str(k): int(v) for k, v in y.value_counts().items()}, #number of records that belongs to each evaluation class
    "training_rows": int(len(X_train)), #number of records used for training
    "testing_rows": int(len(X_test)), #number of records used for testing
    "split": "70% training / 30% testing; stratified; random_state=42", #records the 70% training and 30% testing
    "preprocessing": "Explicit ordinal category order; encoder fitted on training data only", #describes how the categories were encoded
    "model": "DecisionTreeClassifier(criterion='entropy', random_state=42)", #records the type of Decision Tree is used
    "tree_depth": int(model.get_depth()), #records how deep the Decision Tree
    "leaf_rules": int(len(rules)), #records the total number of extracted rules
    "forward_chaining_accuracy": float(forward_accuracy), #stores the accuracy of forward chaining
    "backward_chaining_accuracy": float(backward_accuracy), #stores the accuracy of backward chaining
    "majority_baseline_accuracy": float(baseline_accuracy), #stores the accuracy of baseline model
    "five_fold_cv_accuracy_mean": float(np.mean(cv_scores)), #stores the average accuracy from five-fold cross validation
    "five_fold_cv_accuracy_std": float(np.std(cv_scores, ddof=1)), #stores the standard deviation of the cross validation scores
    "macro_precision": float(macro[0]), #stores macro precision
    "macro_recall": float(macro[1]), #stores macro recall
    "macro_f1": float(macro[2]), #stores macro F1-score
    "weighted_precision": float(weighted[0]), #stores weighted precision
    "weighted_recall": float(weighted[1]), #stores weighted precision
    "weighted_f1": float(weighted[2]), #stores weighted F1-score
    "per_class": per_class, #stores precision, reall, F1-score, and support for each class
    "confusion_matrix_labels": LABELS, #stores the order of the four classes in the confusion matrix
    "confusion_matrix": cm.tolist(), #stores the confusion matrix values
    "forward_backward_predictions_identical": bool(forward_predictions == backward_predictions), #records whether both reasoniing methods gives the same predictions
}

with open(OUTPUT_DIR / "experiment_results.json", "w", encoding="utf-8") as f: #opens the output file which is experiment_results.json
    json.dump(results, f, indent=2) #write the result dictionary into the JSON file

pd.DataFrame({ #creates a table
    "actual": list(y_test), #stores the correct car evaluation #converts the testing labels into list
    "forward_chaining": forward_predictions, #stores forward chaining predictions
    "backward_chaining": backward_predictions, #stores backward chaining predictions
}).to_csv(OUTPUT_DIR / "test_predictions.csv", index=False) #saves the table as CSV file and prevents Pandas from adding an extra column

pd.DataFrame(classification_report( #claculates the classification measurements
    y_test, forward_predictions, labels=LABELS, output_dict=True, zero_division=0 #predicted answers
)).T.to_csv(OUTPUT_DIR / "classification_report.csv") #saves the report into a CSV file

# Convert numerical tree thresholds to readable category groups for rule export.
def describe_condition(feature_index, operator, threshold): #creates a funtion "describe_condition"
    categories = CATEGORY_ORDER[feature_index] #gets the category order for the selected feature
    boundary = int(np.floor(threshold)) #rouns the threshold into its nearest whole number
    left_values = categories[:boundary + 1] # gets the categories on the left side
    right_values = categories[boundary + 1:] #gets the categories on the right side
    if operator == "<=": #checks if the rule uses the less than or equal operation
        return f"{FEATURES[feature_index]} in {{{', '.join(left_values)}}}" #creates a readable condition by using the feature name using the left side categories
    return f"{FEATURES[feature_index]} in {{{', '.join(right_values)}}}" #if operator is greater than, it cretaes a readable condition using the right side categories

with open(OUTPUT_DIR / "extracted_rules.txt", "w", encoding="utf-8") as f: #creates and open a text file
    f.write("EXTRACTED IF-THEN RULES FROM THE TRAINED DECISION TREE\n") #writes a heading into the text file
    f.write("Each root-to-leaf path is one rule.\n\n") #adds explanation that each path from the root to a leaf represents one rule
    for number, (conditions, conclusion) in enumerate(rules, start=1): #loops through all extracted rules
        condition_text = " AND ".join(
            describe_condition(fi, op, threshold) for fi, op, threshold in conditions #converts numerical conditions into names
        ) or "TRUE" #uses true if the rule has no conditions
        f.write(f"RULE {number}: IF {condition_text} THEN class = {conclusion}\n") #writes each rule into the text file in IF-THEN format

# 7. Visualisations
class_counts = y.value_counts().reindex(LABELS) #counts how many cars belong belong to each evaluation
plt.figure(figsize=(8, 5)) #creates a graph with a width of 8 and height of 5
plt.bar(class_counts.index, class_counts.values) #creates a bar graph
plt.title("Car Evaluation Dataset: Class Distribution") #adds a title to the graph
plt.xlabel("Evaluation class") #adds a label to the horizontal axis
plt.ylabel("Number of records") #adds a label to the vertical axis
plt.tight_layout() #adjusts the graph so the labels fit
plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=180) #saves the paragraph as an image
plt.close() #closes the graph

fig, ax = plt.subplots(figsize=(7, 6)) #creates a figure and an area where the confusion matrix will be displayed
image = ax.imshow(cm, interpolation="nearest") #displays the confusion matrix as an image
ax.figure.colorbar(image, ax=ax) #adds a colour scale
ax.set(
    xticks=np.arange(len(LABELS)), yticks=np.arange(len(LABELS)), #creates position for 4 classes
    xticklabels=LABELS, yticklabels=LABELS, #xticklabels=displays the predicted class name #yticklabels=displays the actual name
    xlabel="Predicted class", ylabel="Actual class", #xlabel=predicted results #ylabels=actual results
    title="Confusion Matrix: Forward Chaining" #heading for the graph
)
plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor") #rotates the horizontal class labels by 30 degrees
threshold = cm.max() / 2.0 #calculates half of the largest number
for row in range(cm.shape[0]): #loops through every row of confusion matrix
    for col in range(cm.shape[1]): #loops through every column
        ax.text(col, row, format(cm[row, col], "d"), ha="center", va="center", #displays the numerical value inside a cell
                color="white" if cm[row, col] > threshold else "black")
fig.tight_layout() #adjust the layout
fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=180) #saves the confusion matrix as image
plt.close(fig) #close the figure

importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values() #calculates and organizes the importance of each input feature
plt.figure(figsize=(8, 5)) #crates a graph width=8 and height=5
plt.barh(importance.index, importance.values) #creates a horizontal bar graph
plt.title("Decision Tree Feature Importance") #graph title
plt.xlabel("Importance") #labels the horizontal axis
plt.ylabel("Input feature") #labels the vertical axis
plt.tight_layout() #adjusts the graph
plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=180) #saves the graph as image
plt.close() #closes the graph

method_names = ["Forward chaining", "Backward chaining", "Majority baseline", "5-fold CV mean"] #creates a list containing the names of the four methods being compared
method_scores = [forward_accuracy, backward_accuracy, baseline_accuracy, float(np.mean(cv_scores))] #creates list containing the accuracy results
plt.figure(figsize=(9, 5)) #graph area
plt.bar(method_names, method_scores) #creates a bar graph comparing the accuracy
plt.ylim(0, 1.05) #sets the vertical axis from 0 to 1.05
plt.ylabel("Accuracy") #labels the vertical axis
plt.title("Model and Evaluation Accuracy Comparison") #graph title
plt.xticks(rotation=18, ha="right") #rotates the horizontal labels by 18 degress
plt.tight_layout() #adjusts the graph layout
plt.savefig(OUTPUT_DIR / "accuracy_comparison.png", dpi=180) #saves the accuracy comparison graph
plt.close() #closes the graph

# 8. Console summary
print("=" * 60) #repeats the equal sign 60 times
print("RULE-BASED AI: CAR EVALUATION RESULTS") 
print("=" * 60)
print(f"Dataset rows: {len(df)}") #displays the total number of datasets
print(f"Training rows: {len(X_train)} | Testing rows: {len(X_test)}") #(x_train)=number of training records (y_train)=number of testing records
print(f"Tree depth: {model.get_depth()} | Extracted rules: {len(rules)}") #displays the total number of extracted rules
print(f"Forward chaining accuracy:  {forward_accuracy:.4%}") #displays the accuracy measurements
print(f"Backward chaining accuracy: {backward_accuracy:.4%}")
print(f"Majority baseline accuracy: {baseline_accuracy:.4%}")
print(f"5-fold CV accuracy: {np.mean(cv_scores):.4%} (± {np.std(cv_scores, ddof=1):.4%})") #the average five-fold cross validation accuracy
print(f"Macro F1: {macro[2]:.4f} | Weighted F1: {weighted[2]:.4f}") #displays the macro F1-score and weighted F1-score
print("\nPer-class classification report:") #displays the heading
print(classification_report(y_test, forward_predictions, labels=LABELS, zero_division=0)) #displays the detailed classification report
print("Confusion matrix (actual rows, predicted columns):") #displays the confusion matrix
print(cm)
print(f"\nAll output files saved in: {OUTPUT_DIR}") #displays the location of the folder containing all the saved results.
