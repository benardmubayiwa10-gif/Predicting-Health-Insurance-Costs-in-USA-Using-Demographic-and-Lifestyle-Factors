###############################################################
# HEALTH INSURANCE COST ANALYSIS - USA
###############################################################

###############################################################
# 1. LOAD LIBRARIES
###############################################################

# Run once if packages are not installed
# install.packages(c("tidyverse","caret","randomForest","class","corrplot","readxl"))

library(tidyverse)
library(caret)
library(randomForest)
library(class)
library(corrplot)
library(readxl)

###############################################################
# 2. LOAD DATA (FROM EXCEL OR CSV)
###############################################################

# If dataset is CSV
insurance <- read.csv("insurance.csv", stringsAsFactors = FALSE)

# If dataset is Excel (.xlsx) use this instead
# insurance <- read_excel("insurance.xlsx")

str(insurance)
summary(insurance)

###############################################################
# 3. CHECK FOR MISSING VALUES
###############################################################

colSums(is.na(insurance))

###############################################################
# 4. DATA CLEANING
###############################################################

# Convert categorical variables
insurance$sex <- as.factor(insurance$sex)
insurance$smoker <- as.factor(insurance$smoker)
insurance$region <- as.factor(insurance$region)

# Handle missing values (remove rows with NA)
insurance <- na.omit(insurance)

# Verify missing values removed
colSums(is.na(insurance))

###############################################################
# 5. CREATE COST CATEGORY (FOR MACHINE LEARNING)
###############################################################

insurance$cost_category <- ifelse(insurance$charges >
                                    median(insurance$charges),
                                  "High","Low")

insurance$cost_category <- as.factor(insurance$cost_category)

###############################################################
# 6. CORRELATION MATRIX
###############################################################

numeric_vars <- insurance[,c("age","bmi","children","charges")]

cor_matrix <- cor(numeric_vars)

corrplot(cor_matrix, method="circle")

###############################################################
# 7. SCATTER PLOTS
###############################################################

plot(insurance$age, insurance$charges,
     main="Age vs Insurance Charges",
     xlab="Age",
     ylab="Charges")

plot(insurance$bmi, insurance$charges,
     main="BMI vs Insurance Charges",
     xlab="BMI",
     ylab="Charges")

###############################################################
# 8. TIME TREND ANALYSIS
###############################################################

plot(insurance$age, insurance$charges,
     type="l",
     main="Health Cost Trend by Age",
     xlab="Age",
     ylab="Charges")

###############################################################
# 9. BOXPLOTS (GROUP COMPARISON)
###############################################################

boxplot(charges ~ smoker,
        data=insurance,
        main="Insurance Charges by Smoking Status",
        xlab="Smoker",
        ylab="Charges")

boxplot(charges ~ sex,
        data=insurance,
        main="Insurance Charges by Gender",
        xlab="Sex",
        ylab="Charges")

###############################################################
# 10. ANOVA TEST
###############################################################

anova_model <- aov(charges ~ smoker, data=insurance)

summary(anova_model)

###############################################################
# 11. LINEAR REGRESSION MODEL
###############################################################

lm_model <- lm(charges ~ age + bmi + children +
                 smoker + sex + region,
               data=insurance)

summary(lm_model)

###############################################################
# 12. TRAIN TEST SPLIT
###############################################################

set.seed(123)

train_index <- createDataPartition(insurance$cost_category,
                                   p=0.7,
                                   list=FALSE)

train <- insurance[train_index, ]
test <- insurance[-train_index, ]

###############################################################
# 13. PREPARE DATA FOR KNN
###############################################################

train_x <- train[,c("age","bmi","children")]
test_x <- test[,c("age","bmi","children")]

# Scale numeric variables
train_x <- scale(train_x)
test_x <- scale(test_x)

train_y <- train$cost_category
test_y <- test$cost_category

###############################################################
# 14. KNN MODEL
###############################################################

knn_pred <- knn(train_x,
                test_x,
                train_y,
                k=5)

###############################################################
# 15. CONFUSION MATRIX (KNN)
###############################################################

confusionMatrix(as.factor(knn_pred), test_y)

###############################################################
# 16. RANDOM FOREST MODEL
###############################################################

rf_model <- randomForest(cost_category ~ age +
                           bmi + children +
                           smoker + sex + region,
                         data=train,
                         ntree=500)

rf_pred <- predict(rf_model, test)

###############################################################
# 17. CONFUSION MATRIX (RANDOM FOREST)
###############################################################

confusionMatrix(rf_pred, test_y)

###############################################################
# 18. VARIABLE IMPORTANCE
###############################################################

varImpPlot(rf_model)

###############################################################
# END OF SCRIPT
###############################################################