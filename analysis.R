# Project 3: Customer Segmentation, Retention Modeling, and Marketing Allocation
# Math 167R
#
# Workflow:
# 1. Build one row per household.
# 2. Summarize behavior with PCA.
# 3. Discover groups with k-means.
# 4. Predict future return behavior with logistic regression.
# 5. Allocate a $1,000,000 marketing budget.
#
# IMPORTANT: The code calculates evidence. You must interpret the components,
# name the clusters, and defend the marketing allocation in your own words.

# STEP 0: SETUP ---------------------------------------------------------------

# Install once if needed:
# install.packages(c("completejourney", "tidyverse", "tidymodels",
#                    "factoextra", "cluster", "car", "scales"))

library(completejourney)
library(tidyverse)
library(tidymodels)
library(factoextra)
library(cluster)
library(car)
library(scales)

set.seed(167)
dir.create("figures", showWarnings = FALSE)

# STEP 1: LOAD AND INSPECT THE DATA -------------------------------------------

data(demographics)
data(transactions_sample)
data(products)

glimpse(transactions_sample)
glimpse(demographics)
glimpse(products)

transactions_sample |>
  summarise(
    earliest_date = min(as.Date(transaction_timestamp)),
    latest_date = max(as.Date(transaction_timestamp))
  )

# BUSINESS QUESTION:
# Use January-September behavior to predict whether a household returns
# during October-December.

feature_start <- as.Date("2017-01-01")
feature_end <- as.Date("2017-09-30")
holdout_start <- as.Date("2017-10-01")
holdout_end <- as.Date("2017-12-31")

# STEP 2: BUILD THE HOUSEHOLD-LEVEL DATASET -------------------------------

transactions <- transactions_sample |>
  mutate(transaction_date = as.Date(transaction_timestamp)) |>
  left_join(
    products |>
      select(product_id, manufacturer_id, department, brand),
    by = "product_id"
  )

feature_transactions <- transactions |>
  filter(transaction_date >= feature_start,
         transaction_date <= feature_end)

holdout_transactions <- transactions |>
  filter(transaction_date >= holdout_start,
         transaction_date <= holdout_end)

# Every row below represents one household.
feature_data <- feature_transactions |>
  group_by(household_id) |>
  summarise(
    last_purchase = max(transaction_date),
    recency = as.integer(feature_end - last_purchase),
    frequency = n_distinct(basket_id),
    monetary = sum(sales_value, na.rm = TRUE),
    product_diversity = n_distinct(product_id),
    category_count = n_distinct(department),
    manufacturer_count = n_distinct(manufacturer_id),
    coupon_transactions = n_distinct(
      basket_id[coupon_disc != 0 | coupon_match_disc != 0]
    ),
    .groups = "drop"
  ) |>
  mutate(
    avg_basket = monetary / frequency,
    coupon_rate = coupon_transactions / frequency
  )

# Retained = 1 if the household purchased at least once during the holdout.
retention_data <- holdout_transactions |>
  distinct(household_id) |>
  mutate(retained = 1L)

customer_data <- feature_data |>
  left_join(retention_data, by = "household_id") |>
  mutate(retained = replace_na(retained, 0L)) |>
  left_join(demographics, by = "household_id")

# Demographic fields are ranges/categories, so these are approximate midpoints.
customer_data <- customer_data |>
  mutate(
    age_mid = case_when(
      age == "19-24" ~ 21.5,
      age == "25-34" ~ 29.5,
      age == "35-44" ~ 39.5,
      age == "45-54" ~ 49.5,
      age == "55-64" ~ 59.5,
      age == "65+" ~ 70,
      TRUE ~ NA_real_
    ),
    income_mid = case_when(
      income == "Under 15K" ~ 10,
      income == "15-24K" ~ 19.5,
      income == "25-34K" ~ 29.5,
      income == "35-49K" ~ 42,
      income == "50-74K" ~ 62,
      income == "75-99K" ~ 87,
      income == "100-124K" ~ 112,
      income == "125-149K" ~ 137,
      income == "150-174K" ~ 162,
      income == "175-199K" ~ 187,
      income == "200-249K" ~ 224,
      income == "250K+" ~ 275,
      TRUE ~ NA_real_
    ),
    household_size_numeric = case_when(
      household_size == "1" ~ 1,
      household_size == "2" ~ 2,
      household_size == "3" ~ 3,
      household_size == "4" ~ 4,
      household_size == "5+" ~ 5,
      TRUE ~ NA_real_
    )
  )

customer_data |>
  summarise(
    households = n(),
    retention_rate = mean(retained),
    average_spending = mean(monetary, na.rm = TRUE)
  )

# TODO: Add a short interpretation of the sample size and retention rate
# to the Quarto report.

# STEP 3: PRINCIPAL COMPONENT ANALYSIS -------------------------------------

pca_input <- customer_data |>
  select(
    household_id,
    recency, frequency, monetary, avg_basket,
    product_diversity, category_count, manufacturer_count,
    coupon_rate, age_mid, income_mid, household_size_numeric
  )

pca_variables <- pca_input |>
  select(-household_id) |>
  # Keep all households in the PCA. Missing demographic values are replaced
  # with the median of the observed values for that variable.
  mutate(across(
    everything(),
    ~ replace_na(.x, median(.x, na.rm = TRUE))
  ))

pca_result <- prcomp(pca_variables, center = TRUE, scale. = TRUE)

explained_variance <- tibble(
  component = paste0("PC", seq_along(pca_result$sdev)),
  variance_explained = pca_result$sdev^2 / sum(pca_result$sdev^2)
) |>
  mutate(cumulative_variance = cumsum(variance_explained))

print(explained_variance)
fviz_eig(pca_result, addlabels = TRUE)

loadings <- as.data.frame(pca_result$rotation) |>
  rownames_to_column("variable")

print(loadings |> select(variable, PC1, PC2, PC3))

# TODO: Interpret PC1, PC2, and PC3 using the largest loadings.
# Do not call a component "customer value" without evidence.

pca_scores <- as_tibble(pca_result$x[, 1:3]) |>
  bind_cols(pca_input |> select(household_id))

customer_data <- customer_data |>
  left_join(pca_scores, by = "household_id")

ggplot(
  customer_data |> filter(!is.na(PC1), !is.na(PC2)),
  aes(PC1, PC2)
) +
  geom_point(alpha = 0.35) +
  theme_minimal() +
  labs(title = "Households on the First Two Principal Components")

# STEP 4: K-MEANS CLUSTERING -----------------------------------------------

cluster_data <- customer_data |>
  select(household_id, PC1, PC2, PC3) |>
  drop_na()

fviz_nbclust(cluster_data |> select(PC1, PC2, PC3),
             kmeans, method = "wss", k.max = 6)

fviz_nbclust(cluster_data |> select(PC1, PC2, PC3),
             kmeans, method = "silhouette", k.max = 6)

# CHANGE THIS after reviewing elbow, silhouette, size, stability, and usefulness.
chosen_k <- 4

kmeans_result <- kmeans(
  cluster_data |> select(PC1, PC2, PC3),
  centers = chosen_k,
  nstart = 50
)

cluster_assignments <- cluster_data |>
  mutate(cluster = factor(kmeans_result$cluster)) |>
  select(household_id, cluster)

customer_data <- customer_data |>
  left_join(cluster_assignments, by = "household_id")

fviz_cluster(kmeans_result,
             data = cluster_data |> select(PC1, PC2, PC3),
             geom = "point", ellipse.type = "convex")

cluster_profile <- customer_data |>
  group_by(cluster) |>
  summarise(
    customers = n(),
    percent_customers = n() / nrow(customer_data),
    median_recency = median(recency, na.rm = TRUE),
    median_frequency = median(frequency, na.rm = TRUE),
    median_monetary = median(monetary, na.rm = TRUE),
    median_avg_basket = median(avg_basket, na.rm = TRUE),
    median_product_diversity = median(product_diversity, na.rm = TRUE),
    return_rate = mean(retained, na.rm = TRUE),
    .groups = "drop"
  )

print(cluster_profile)

# TODO: Create labels only after examining cluster_profile.
segment_labels <- tribble(
  ~cluster, ~segment, ~marketing_action,
  1, "REPLACE WITH YOUR LABEL", "REPLACE WITH YOUR ACTION",
  2, "REPLACE WITH YOUR LABEL", "REPLACE WITH YOUR ACTION",
  3, "REPLACE WITH YOUR LABEL", "REPLACE WITH YOUR ACTION",
  4, "REPLACE WITH YOUR LABEL", "REPLACE WITH YOUR ACTION"
) |>
  mutate(cluster = factor(cluster))

customer_data <- customer_data |>
  left_join(segment_labels, by = "cluster")

segment_summary <- customer_data |>
  group_by(segment) |>
  summarise(
    customers = n(),
    percent_customers = n() / nrow(customer_data),
    median_recency = median(recency, na.rm = TRUE),
    median_frequency = median(frequency, na.rm = TRUE),
    median_monetary = median(monetary, na.rm = TRUE),
    return_rate = mean(retained, na.rm = TRUE),
    .groups = "drop"
  )

print(segment_summary)

# STEP 5: LOGISTIC REGRESSION ----------------------------------------------

model_data <- customer_data |>
  select(
    household_id, retained, recency, frequency, monetary,
    avg_basket, product_diversity, category_count,
    manufacturer_count, coupon_rate, age_mid, income_mid,
    household_size_numeric, cluster, segment
  ) |>
  mutate(
    retained = factor(retained, levels = c(0, 1), labels = c("no", "yes")),
    cluster = factor(cluster),
    segment = factor(segment),
    # These transformations allow an ordinary logistic model to capture
    # diminishing returns and simple nonlinear relationships.
    log_monetary = log1p(monetary),
    log_frequency = log1p(frequency),
    log_product_diversity = log1p(product_diversity),
    recency_squared = recency^2,
    frequency_recency = frequency * recency,
    coupon_recency = coupon_rate * recency
  ) |>
  drop_na()

model_split <- initial_split(model_data, prop = 0.80, strata = retained)
train_data <- training(model_split)
test_data <- testing(model_split)

logistic_model <- logistic_reg() |>
  set_engine("glm") |>
  set_mode("classification")

logistic_recipe <- recipe(
  retained ~ .,
  data = train_data
) |>
  # The cluster indicator is omitted from this baseline model because it can
  # create separation. A separate cluster comparison can be added later.
  step_rm(household_id, segment, cluster) |>
  step_impute_median(all_numeric_predictors()) |>
  step_normalize(all_numeric_predictors()) |>
  step_zv(all_predictors()) |>
  step_dummy(all_nominal_predictors())

logistic_workflow <- workflow() |>
  add_recipe(logistic_recipe) |>
  add_model(logistic_model)

logistic_fit <- fit(logistic_workflow, data = train_data)

test_predictions <- predict(logistic_fit, test_data, type = "prob") |>
  bind_cols(predict(logistic_fit, test_data, type = "class")) |>
  bind_cols(test_data |> select(retained))

print(metric_set(accuracy, sensitivity, specificity, ppv)(
  test_predictions, truth = retained, estimate = .pred_class
))

print(roc_auc(test_predictions, truth = retained, .pred_yes))

print(conf_mat(test_predictions, truth = retained, estimate = .pred_class))

# Cross-validation checks whether performance is consistent across multiple
# train/test partitions rather than depending on one random split.
cv_folds <- vfold_cv(model_data, v = 5, strata = retained)

cv_results <- fit_resamples(
  logistic_workflow,
  resamples = cv_folds,
  metrics = metric_set(roc_auc, accuracy, sens, spec),
  control = control_resamples(save_pred = TRUE)
)

print(collect_metrics(cv_results))

test_predictions |>
  roc_curve(truth = retained, .pred_yes) |>
  autoplot()

segment_performance <- test_predictions |>
  bind_cols(test_data |> select(segment)) |>
  group_by(segment) |>
  summarise(
    customers = n(),
    predicted_return_rate = mean(.pred_yes),
    actual_return_rate = mean(retained == "yes"),
    .groups = "drop"
  )

print(segment_performance)

# STEP 6: MULTICOLLINEARITY -----------------------------------------------

vif_model <- glm(
  retained == "yes" ~ recency + frequency + monetary + avg_basket +
    product_diversity + category_count + manufacturer_count + coupon_rate +
    age_mid + income_mid + household_size_numeric,
  data = model_data,
  family = binomial
)

print(car::vif(vif_model))

# TODO: Explain whether correlated predictors create a multicollinearity concern.
# Discuss whether PCA or clusters improve model stability or interpretation.

# STEP 7: PREDICTIONS AND THE $1,000,000 BUDGET ----------------------------

all_predictions <- predict(logistic_fit, new_data = model_data, type = "prob") |>
  select(.pred_yes) |>
  bind_cols(model_data |> select(household_id))

customer_data <- customer_data |>
  left_join(all_predictions, by = "household_id") |>
  rename(predicted_return_probability = .pred_yes)

segment_prediction_summary <- customer_data |>
  group_by(segment) |>
  summarise(
    customers = n(),
    predicted_return_rate = mean(predicted_return_probability, na.rm = TRUE),
    median_monetary = median(monetary, na.rm = TRUE),
    median_frequency = median(frequency, na.rm = TRUE),
    median_recency = median(recency, na.rm = TRUE),
    .groups = "drop"
  )

print(segment_prediction_summary)

# Replace these example allocations with your evidence-based decision.
budget_plan <- tribble(
  ~segment, ~allocation,
  "REPLACE WITH SEGMENT 1", 250000,
  "REPLACE WITH SEGMENT 2", 400000,
  "REPLACE WITH SEGMENT 3", 100000,
  "REPLACE WITH SEGMENT 4", 250000
)

budget_table <- segment_prediction_summary |>
  left_join(budget_plan, by = "segment") |>
  mutate(percent_budget = allocation / sum(allocation, na.rm = TRUE))

print(budget_table)
stopifnot(sum(budget_plan$allocation) == 1000000)

# TODO: Explain why the highest predicted-return segment did or did not
# receive the most money. Predicted return is not incremental response.

# STEP 8: SAVE KEY TABLES --------------------------------------------------

write_csv(cluster_profile, "cluster_profile.csv")
write_csv(segment_summary, "segment_summary.csv")
write_csv(segment_prediction_summary, "segment_prediction_summary.csv")
write_csv(budget_table, "budget_table.csv")

# FINAL BUSINESS QUESTION:
# How would you run a randomized treatment/control experiment to determine
# whether the marketing spending caused additional purchases?

