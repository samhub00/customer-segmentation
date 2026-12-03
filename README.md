# Customer Segmentation, Retention Modeling, and Marketing Allocation

This project uses the completejourney R package to analyze household purchasing behavior.

## Project goal

The analysis answers three questions:

1. What types of customers does the company have?
2. Which customers are likely to return during the holdout period?
3. How should the company allocate a $1,000,000 marketing budget?

## Files

- analysis.R: Standalone commented R script
- customer_segmentation.qmd: Quarto report template with research phases and insight boxes
- README.md: Project documentation

## Methods

- Household-level feature construction
- Principal Component Analysis
- K-means clustering
- Business-oriented customer segmentation
- Logistic regression
- ROC-AUC, confusion matrix, sensitivity, specificity, and precision
- Evidence-based marketing budget allocation

## Reproduction

Open the project in RStudio and install the packages below if needed:

~~~r
install.packages(c(
  "completejourney", "tidyverse", "tidymodels", "factoextra",
  "cluster", "car", "scales"
))
~~~

Run the Quarto document from top to bottom. Replace all text marked YOUR INSIGHT, TODO, or REPLACE WITH YOUR LABEL before submitting.

