# Random Forest Classifier from Scratch

This project shows the implementation of a Random Forest Classifier from scratch. It shows the full process from selecting a dataset, bootstrap sampling, decision tree construction, random forest creation using the decision trees, model evaluation, and a comparison to Scikit Learn's RandomForestClassifier model. 

## Dataset

I wanted to use a dataset that actually meant something to me and could help people in a real life scenario. Diabetes is very common in my family, so I chose a dataset titled "[Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/mohankrishnathalla/diabetes-health-indicators-dataset)" from [kaggle.com](https://www.kaggle.com/). Understanding which health indicators predict diabetes can genuinely help people. 

### Preprocessing

This dataset has over 100,000 rows and 31 columns. It had no missing values and was already clean. The features have a mix of numerical and categorical data. Some of the features include BMI, blood pressure, cholesterol levels, physical activity, gender, ethnicity, smoking status, and family history of diabetes just to name a few. The target feature is labeled `diagnosed_diabetes` which a 1 meaning the person is diagnosed with diabetes and a 0 meaning they do not have diabetes.

The features `diabetes_stage`, `glucose_fasting`, `hba1c`, and `diabetes_risk_score` were removed during preprocessing. These features are highly correlated to the `diagnosed_diabetes` target variable. They would make it so the tree would predict the outcome very easily. Also, in real life, this data would not be available for making a prediction, so our model would be falsely giving correct results. 

Label Encoding was done to the features `gender`, `ethnicity`, `education_level`, `income_level`, `employment_status`, and `smoking_status`. Label encoding replaces the categorical features with numerical values. For example, I first looked at the unique values in the gender column which are `Male`, `Female`, and `Other`. I then replaced those values with `Male` -> `0`, `Female` -> `1`, and `Other` -> `2`. This type of encoding is called [label encoding](https://feaz-book.com/categorical-label). This now allows the model to process these categorical values numerically.

The dataset has over 100,000 samples which was too large for my computer to handle. So, I randomly selected 3,000 samples which is plenty above the 2,000 sample minimum for this project. I also used a random_state of 110 to ensure reproducible results. 

Finally, the data was split into a training and testing dataset with a 80/20 split respectively. 

## Methodology

### Bootstrap Sampling

Each decision tree in a random forest is trained on a bootstrap sample. This is a random sample of the training data that has something called replacement. Meaning that some rows appear multiple times while some don't appear at all in the bootstrap. The rows that were not selected are called the out-of-bag (OOB) samples. The OOB samples are the internal validation set for estimating model error. 

### Decision Tree Construction

The decision trees were created by finding the best split across the randomly selected features. We randomly selected features in each decision tree to create unique trees for our random forest. At each split, the maximum information gain is calculated using either Gini Impurity or Entropy. Once the recursion of the tree stops after one of the conditions of maximum depth, number of samples per split, and number of samples per leaf node, the majority class of the samples in the leaf node are calculated and returned. 

### Random Forest Construction

The random forest is constructed by using the boostrap sampling combined with the decision tree to create multiple decision trees. These trees are then aggregated by selecting the majority vote across all of the trees. 

### Model Parameters

The parameters used in both the scratch and sklearn models are:
- `n_trees`: number of decision trees in the forest
    - A value of 10 was used. 
- `depth`: Maximum depth of each decision tree
    - A value of 5 was used
- `min_samples_split`: minimum number of samples required to split a node
    - A value of 2 was used
- `min_samples_leaf`: minimum number of samples required to be at a leaf node
    - A value of 1 was used
- `criterion`: Impurity measure used to evaluate splits
    - Both 'gini' and 'entropy' were used

## Evaluation Results

All of the evaluations were done on the same set of test data for consistent results

### From Scratch Random Forest Using Gini

| Accuracy | Precision | Recall | F1 Score |
|:--------:|:---------:|:------:|:--------:|
| 0.606667 | 0.618677 | 0.888268 | 0.729358 |

The from Scratch Random Forest Using Gini has high recall which means that it correctly indentifies most diabetes cases. On the other hand, it has low precision which indicates many false positives. 

### From Scratch Random Forest Using Entropy

| Accuracy | Precision | Recall | F1 Score |
|:--------:|:---------:|:------:|:--------:|
| 0.663333 | 0.652344 | 0.932961 | 0.767816 |

The from Scratch Random Forest Using Entropy improved on the Gini model in all evaluation metrics. The highest metric out of all of the models was recall with a value of 93.3%. 

### Scikit Learn Random Forest Using Gini

| Accuracy | Precision | Recall | F1 Score |
|:--------:|:---------:|:------:|:--------:|
| 0.800000 | 0.856287 | 0.798883 | 0.826590 |

The Scikit Learn Random Forest Using Gini scored higher and had overall better performance than the from scratch model.

### Scikit Learn Random Forest Using Entropy

| Accuracy | Precision | Recall | F1 Score |
|:--------:|:---------:|:------:|:--------:|
| 0.818333 | 0.887850 | 0.796089 | 0.839470 |

The Scikit Learn Random Forest Using Entropy scored the best out of all of the models with an accuracy of 81.83%, precision of 88.79%, and F1 Score of 83.95%. 
  

## Comparative Analysis

| Model | Accuracy | Precision | Recall | F1 Score |
|------:|:--------:|:---------:|:------:|:--------:|
| Scratch Random Forest Gini | 0.606667 | 0.618677 | 0.888268 | 0.729358 |
| Scikit Learn Random Forest Gini | 0.800000 | 0.856287 | 0.798883 | 0.826590 |
| Scratch Random Forest Entropy | 0.663333 | 0.652344 | 0.932961 | 0.767816 |
| Scikit Learn Random Forest Entropy | 0.818333 | 0.887850 | 0.796089 | 0.839470 |

Overall, the Scikit Learn models outperformed the from scratch models drastically in all categories except recall. This is very interesting because the high recall from the scratch models means the model detects a higher portion of actual diabetes cases. The only problem is that this high recall comes at the cost of falsely identifying people who don't have diabetes as diabetic or high false positives. 

The Scikit Learn Random Forest model has optimized algorithms and is able to handle edge cases better than my from scratch implementation. However, I think my scratch implementation successfully demonstrates how a random forest works. I fully show each step of the process form getting a dataset, manipulating the dataset, creating the bootstrap sampling, creating decision trees, use majority voting, and using those tress to create a random forest. 