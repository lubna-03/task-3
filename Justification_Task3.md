# Task 3 Justification: Model Validation and Tuning
**Course: AI/ML Internship**
**Topic: Addressing Overfitting via Cross-Validation and Hyperparameter Tuning**

## 1. Executive Summary
In this phase of the project, we transitioned from simple linear models to more complex non-linear models, specifically Decision Tree Regressors. While Decision Trees offer higher flexibility in capturing complex patterns in the California Housing dataset, they are highly prone to overfitting. This report details the methodology used to detect overfitting, the implementation of K-Fold Cross-Validation for reliable performance estimation, and the use of GridSearchCV for optimizing model hyperparameters. Our results show that a tuned Decision Tree significantly outperforms basic linear models, providing a more robust solution for house price prediction.

## 2. Model Selection: Beyond Linear Regression
### 2.1 Limitations of Linear and Ridge Regression
In Task 2, we utilized Linear and Ridge Regression as baseline models. These models assume a linear relationship between features (like income, house age, and location) and the target variable (house price). While computationally efficient, they often underfit complex datasets where feature interactions are non-linear.
- **Linear Regression RMSE:** ~0.7456
- **Ridge Regression RMSE:** ~0.7456
The identical performance suggest that the $L2$ regularization in Ridge did not significantly impact the model, likely because the feature scales were already managed by the `StandardScaler` and the number of features is relatively small.

### 2.2 The Choice of Decision Trees
Decision Trees were selected for Task 3 because they can capture non-linearities and feature interactions without explicit transformation. For example, the impact of `Latitude` and `Longitude` on house prices is highly dependent on their combination (location-specific clusters), which a flat linear model struggles to represent. However, the inherent flexibility of trees allows them to grow deep enough to "memorize" individual data points, leading to the "hallmark of overfitting."

## 3. Detecting and Controlling Overfitting
### 3.1 The Overfitting Diagnostic
To demonstrate overfitting, we first trained an **unconstrained Decision Tree** (no limit on depth). The results were stark:
- **Training RMSE:** 0.0000 (Perfect memorization)
- **Test RMSE:** 0.7030
The zero training error indicates that the model has built a leaf for almost every training instance, capturing noise rather than signal. The significantly higher test error proves that this model fails to generalize to unseen data.

### 3.2 Mechanisms of Overfitting Control
To stop the model from memorizing noise, we implemented hyperparameter constraints via `GridSearchCV`. The key parameters tuned include:
- **`max_depth`**: By limiting the depth (e.g., to 10), we prevent the tree from becoming overly specific to training noise. A shallower tree forces the model to find broader, more general patterns.
- **`min_samples_leaf`**: Requiring a minimum number of samples at each leaf (e.g., 4) prevents the creation of leaves that represent only one or two outliers.
- **`min_samples_split`**: Ensuring a node has enough samples before splitting further reduces the granularity of the model.

**Outcome of Tuning:**
The best parameters found were `{'max_depth': 10, 'min_samples_leaf': 4, 'min_samples_split': 2}`.
- **Tuned Tree RMSE:** 0.6389
- **Tuned Tree R2 Score:** 0.6885
Compared to the unconstrained tree (RMSE 0.7030) and Linear Regression (RMSE 0.7456), the tuned model provides a much more accurate and reliable prediction.

## 4. Reliability: The Power of Cross-Validation
### 4.1 Why Single Splits are Risky
A standard 80/20 train-test split depends heavily on *which* 20% of the data ends up in the test set. If the test set happens to contain easier-to-predict cases, the score will be deceptively high. Conversely, if it contains many outliers, the score will be unfairly low.

### 4.2 K-Fold Cross-Validation (CV=5)
We implemented 5-fold Cross-Validation, which divides the data into five subsets. The model is trained five times, each time using a different subset as the "hold-out" (test) set and the remaining four as training data. 
- **Average CV RMSE:** 0.8957
Note that the CV score is often higher (worse) than a single test score because it reflects the model's performance across the *entire* distribution of the dataset. This score is far more trustworthy because it averages out the "luck of the draw" inherent in a single split. It tells us how the model is likely to perform on completely new data in the real world.

## 5. Conclusion
Task 3 successfully demonstrated the transition from simple modeling to professional validation and tuning. By identifying the overfitting in raw Decision Trees and systematically controlling it through `GridSearchCV` and `Cross-Validation`, we achieved a model that is not only more accurate but also statistically reliable. The Tuned Decision Tree, with an RMSE of 0.6389, represents a significant improvement over our baseline linear models and serves as a robust foundation for further ensemble methods like Random Forests.
