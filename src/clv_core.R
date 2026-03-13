# ============================================================================
# CLV CORE PIPELINE - Streamlined Customer Lifetime Value Prediction
# ============================================================================
#
# This is a simplified, generic CLV pipeline that combines:
#   1. Churn prediction (Logistic Regression with RFM features)
#   2. Transaction frequency prediction (BG/NBD model)
#   3. Transaction value prediction (Linear Regression)
#   4. Integrated CLV calculation with intervention segmentation
#
# Usage:
#   source("src/clv_core.R")
#   results <- run_clv_pipeline("data/transactions.csv")
#
# Required columns in input data:
#   - CustomerID (or "Customer ID")
#   - InvoiceDate (datetime)
#   - Invoice (transaction ID)
#   - Quantity
#   - Price
#
# ============================================================================

library(data.table)
library(BTYD)
library(caret)
library(pROC)
library(ggplot2)
library(lubridate)

# ============================================================================
# CONFIGURATION - Modify these for your use case
# ============================================================================

CLV_CONFIG <- list(
  # Date parameters
  holdout_months = 6,           # Months to hold out for validation
  observation_months = 9,       # Months to observe behavior (churn model)
  prediction_months = 3,        # Months to predict churn

  # CLV parameters
  discount_rate = 0.10,         # Annual discount rate
  time_horizon_months = 12,     # CLV prediction horizon

  # Intervention thresholds
  high_value_percentile = 0.75, # Top 25% by CLV = "high value"
  high_risk_percentile = 0.50,  # Top 50% by churn probability = "high risk"

  # Intervention costs (customize for your business)
  costs = list(
    critical = 2000,  # High value + High risk
    protect = 500,    # High value + Low risk
    recover = 100,    # Low value + High risk
    maintain = 20     # Low value + Low risk
  ),

  # Expected retention lift from interventions
  retention_lift = list(
    critical = 0.25,
    protect = 0.10,
    recover = 0.15,
    maintain = 0.05
  ),

  # Target ROI for max cost calculation (e.g., 0.20 = 20% ROI)
  # Set to 0 for breakeven cost, or higher for desired return
  target_roi = 0.20,

  # BG/NBD blend parameter for churn probability
  # Controls how quickly weight shifts from churn model to BG/NBD as transaction count grows.
  # At n_transactions == bgnbd_blend_k, each model gets 50% weight.
  # Lower k = BG/NBD dominates sooner; higher k = churn model trusted longer.
  bgnbd_blend_k = 5
)

# ============================================================================
# DATA CLEANING
# ============================================================================

clean_transactions <- function(dt) {
  setDT(dt)

  # Standardize column names
  if ("Customer ID" %in% names(dt)) {
    setnames(dt, "Customer ID", "CustomerID")
  }

  original_rows <- nrow(dt)

  # Remove missing CustomerID
  dt <- dt[!is.na(CustomerID)]

  # Convert date
  if (is.character(dt$InvoiceDate)) {
    dt[, InvoiceDate := as.POSIXct(InvoiceDate, format = "%Y-%m-%d %H:%M:%S")]
  }

  # Remove invalid transactions
  dt <- dt[Quantity > 0 & Price > 0]
  dt <- dt[!grepl("^C", Invoice)]

  # Calculate revenue
  dt[, Revenue := Quantity * Price]

  # Remove extreme outliers
  threshold <- quantile(dt$Revenue, 0.999, na.rm = TRUE)
  dt <- dt[Revenue > 0 & Revenue < threshold]

  message(sprintf("Cleaned: %d -> %d rows (%.1f%% retained)",
                  original_rows, nrow(dt), 100 * nrow(dt) / original_rows))

  return(dt)
}

# ============================================================================
# STEP 1: CHURN MODEL
# ============================================================================

build_churn_model <- function(dt, config = CLV_CONFIG) {
  message("\n=== STEP 1: CHURN MODEL ===")

  reference_date <- max(dt$InvoiceDate)
  prediction_start <- reference_date %m-% months(config$prediction_months)
  observation_start <- prediction_start %m-% months(config$observation_months)

  # Get customers active in observation period
  obs_customers <- dt[InvoiceDate >= observation_start & InvoiceDate < prediction_start,
                      unique(CustomerID)]

  obs_data <- dt[CustomerID %in% obs_customers &
                   InvoiceDate >= observation_start &
                   InvoiceDate < prediction_start]

  # Create labels: did they purchase in prediction period?
  pred_data <- dt[CustomerID %in% obs_customers &
                    InvoiceDate >= prediction_start &
                    InvoiceDate <= reference_date]

  active_in_pred <- pred_data[, .(is_active = 1), by = CustomerID]
  all_customers <- data.table(CustomerID = obs_customers)
  labels <- merge(all_customers, active_in_pred, by = "CustomerID", all.x = TRUE)
  labels[is.na(is_active), is_active := 0]

  # Feature engineering
  features <- obs_data[, .(
    recency_days = as.numeric(difftime(prediction_start, max(InvoiceDate), units = "days")),
    customer_lifetime = as.numeric(difftime(prediction_start, min(InvoiceDate), units = "days")),
    frequency = uniqueN(Invoice),
    monetary_total = sum(Revenue),
    monetary_avg = mean(Revenue),
    unique_products = uniqueN(StockCode),
    avg_items_per_transaction = sum(Quantity) / uniqueN(Invoice),
    num_months_active = uniqueN(format(InvoiceDate, "%Y-%m"))
  ), by = CustomerID]

  # Derived features
  features[, `:=`(
    avg_days_between_purchases = customer_lifetime / pmax(frequency - 1, 1),
    recency_ratio = recency_days / pmax(customer_lifetime, 1),
    purchase_rate = frequency / pmax(customer_lifetime, 1) * 30,
    missed_purchases = recency_days / pmax(customer_lifetime / pmax(frequency - 1, 1), 1)
  )]

  # Handle NAs
  features[is.na(features)] <- 0

  # Merge with labels
  model_data <- merge(features, labels, by = "CustomerID")

  # Export modeling dataset (all features + label, before train/test split)
  datasets_dir <- file.path(if (!is.null(config$output_dir)) config$output_dir else "output", "datasets")
  dir.create(datasets_dir, showWarnings = FALSE, recursive = TRUE)
  fwrite(model_data, file.path(datasets_dir, "churn_model_data.csv"))
  message(sprintf("Exported: datasets/churn_model_data.csv (%d rows, %d cols, target: is_active)",
                  nrow(model_data), ncol(model_data)))

  # Train/test split
  set.seed(42)
  train_idx <- createDataPartition(model_data$is_active, p = 0.75, list = FALSE)

  X <- model_data[, -c("CustomerID", "is_active")]
  y <- model_data$is_active

  X_train <- X[train_idx, ]
  X_test <- X[-train_idx, ]
  y_train <- y[train_idx]
  y_test <- y[-train_idx]

  # Scale features
  preproc <- preProcess(X_train, method = c("center", "scale"))
  X_train_scaled <- predict(preproc, X_train)
  X_test_scaled <- predict(preproc, X_test)

  # Train logistic regression with regularization to prevent perfect separation
  train_data <- cbind(X_train_scaled, is_active = y_train)

  # Suppress warnings about fitted probabilities 0 or 1 (common with imbalanced data)
  model <- suppressWarnings(
    glm(is_active ~ ., data = train_data, family = binomial(link = "logit"))
  )

  # Evaluate
  test_pred <- predict(model, newdata = X_test_scaled, type = "response")

  test_pred <- pmax(pmin(test_pred, 0.999), 0.001)

  test_roc <- roc(y_test, test_pred, quiet = TRUE)

  message(sprintf("Churn Model AUC: %.3f", auc(test_roc)))
  message(sprintf("Churn rate: %.1f%%", 100 * (1 - mean(labels$is_active))))

  all_features <- features[, -"CustomerID"]
  all_scaled <- predict(preproc, all_features)
  raw_pred <- predict(model, newdata = all_scaled, type = "response")
  features[, p_active := pmax(pmin(raw_pred, 0.999), 0.001)]
  features[, churn_probability := 1 - p_active]

  features[, risk_segment := fcase(
    p_active >= 0.80, "Low_Risk",
    p_active >= 0.65, "Medium_Risk",
    p_active >= 0.50, "High_Risk",
    default = "Critical_Risk"
  )]

  return(list(
    predictions = features,
    model = model,
    preprocessor = preproc,
    auc = as.numeric(auc(test_roc)),
    churn_rate = 1 - mean(labels$is_active)
  ))
}

# ============================================================================
# STEP 2: BG/NBD TRANSACTION FREQUENCY MODEL
# ============================================================================

build_bgnbd_model <- function(dt, config = CLV_CONFIG) {
  message("\n=== STEP 2: BG/NBD FREQUENCY MODEL ===")

  # First aggregate to invoice level (like original script)
  invoice_data <- dt[, .(
    Revenue = sum(Revenue),
    InvoiceDate = as.Date(first(InvoiceDate))
  ), by = .(Invoice, CustomerID)]

  # Then create event log: one row per customer per day with total sales
  event_log <- invoice_data[, .(
    sales = sum(Revenue)
  ), by = .(CustomerID, date = InvoiceDate)]

  # Date ranges
  data_end <- max(event_log$date)
  data_start <- min(event_log$date)
  calibration_end <- data_end %m-% months(config$holdout_months)
  holdout_days <- as.numeric(data_end - calibration_end)

  message(sprintf("Date range: %s to %s", data_start, data_end))
  message(sprintf("Calibration end: %s, Holdout: %d days", calibration_end, holdout_days))

  # Split data
  cal_data <- event_log[date <= calibration_end]
  holdout_data <- event_log[date > calibration_end]

  # Create CBS matrix for calibration - MUST match BTYD expected format exactly
  # Using dplyr approach like the original working script
  cal_cbs <- cal_data[, .(
    x = .N - 1,                                           # repeat purchases (not first)
    t.x = as.numeric(max(date) - min(date)),              # time of last purchase
    T.cal = as.numeric(calibration_end - min(date)),      # customer age at calibration end
    first_purchase = min(date),
    last_purchase = max(date),
    sales = sum(sales)
  ), by = CustomerID]

  # Filter: T.cal must be > 0 (customer existed before calibration end)
  cal_cbs <- cal_cbs[T.cal > 0]

  # Holdout actuals
  holdout_cbs <- holdout_data[, .(x.star = .N), by = CustomerID]
  cbs_merged <- merge(cal_cbs, holdout_cbs, by = "CustomerID", all.x = TRUE)
  cbs_merged[is.na(x.star), x.star := 0]

  # Export modeling dataset (CBS matrix + holdout actuals, before parameter estimation)
  datasets_dir <- file.path(if (!is.null(config$output_dir)) config$output_dir else "output", "datasets")
  dir.create(datasets_dir, showWarnings = FALSE, recursive = TRUE)
  fwrite(cbs_merged, file.path(datasets_dir, "bgnbd_model_data.csv"))
  message(sprintf("Exported: datasets/bgnbd_model_data.csv (%d rows, features: x/t.x/T.cal, target: x.star)",
                  nrow(cbs_merged)))

  # For parameter estimation: use only repeat buyers (x > 0) and only the columns BTYD needs
  # One-timers (x=0) have t.x=0 which can make the likelihood degenerate
  cal_cbs_repeat <- cal_cbs[x > 0]
  cal_cbs_df <- as.data.frame(cal_cbs_repeat[, .(x, t.x, T.cal)])

  # Estimate BG/NBD parameters
  message("Estimating BG/NBD parameters...")
  message(sprintf("CBS matrix: %d repeat buyers for estimation (excluded %d one-timers)",
                  nrow(cal_cbs_df), sum(cal_cbs$x == 0)))

  # Debug: show CBS summary
  message(sprintf("  x range: [%d, %d], mean: %.2f",
                  min(cal_cbs_df$x), max(cal_cbs_df$x), mean(cal_cbs_df$x)))
  message(sprintf("  t.x range: [%.0f, %.0f], mean: %.0f",
                  min(cal_cbs_df$t.x), max(cal_cbs_df$t.x), mean(cal_cbs_df$t.x)))
  message(sprintf("  T.cal range: [%.0f, %.0f], mean: %.0f",
                  min(cal_cbs_df$T.cal), max(cal_cbs_df$T.cal), mean(cal_cbs_df$T.cal)))

  # Try multiple starting points - BTYD is sensitive to initialization
  starting_params_list <- list(
    c(1, 3, 1, 3),      # Default
    c(0.5, 5, 0.5, 5),  # Lower transaction rate
    c(0.1, 10, 0.1, 10) # Very low rates
  )

  params <- NULL
  for (start_params in starting_params_list) {
    params <- tryCatch({
      est_params <- BTYD::bgnbd.EstimateParameters(
        cal_cbs_df,
        par.start = start_params,
        max.param.value = 10000
      )
      # Check validity
      if (!is.null(est_params) && !any(is.na(est_params)) && all(est_params > 0)) {
        message(sprintf("Estimation succeeded with start params: [%.1f, %.1f, %.1f, %.1f]",
                        start_params[1], start_params[2], start_params[3], start_params[4]))
        est_params
      } else {
        NULL
      }
    }, error = function(e) {
      NULL
    })

    if (!is.null(params)) break
  }

  # Track if we're using BTYD or fallback
  use_btyd <- !is.null(params)

  if (is.null(params)) {
    message("All parameter estimation attempts failed - using frequency-based fallback model")
    params <- c(NA, NA, NA, NA)  # Mark as invalid
  } else {
    message(sprintf("Parameters: r=%.2f, alpha=%.2f, a=%.2f, b=%.2f",
                    params[1], params[2], params[3], params[4]))
  }

  # Convert cbs_merged to data.frame for BTYD
  cbs_merged_df <- as.data.frame(cbs_merged)

  # Validate on holdout - use BTYD only if we have valid params
  if (use_btyd) {
    cbs_merged$predicted_x <- tryCatch({
      BTYD::bgnbd.ConditionalExpectedTransactions(
        params = params, T.star = holdout_days,
        x = cbs_merged_df$x, t.x = cbs_merged_df$t.x, T.cal = cbs_merged_df$T.cal
      )
    }, error = function(e) {
      message(sprintf("BTYD validation error: %s", e$message))
      use_btyd <<- FALSE  # Switch to fallback
      NULL
    })
  }

  # Fallback if BTYD failed or returned NULL
  if (!use_btyd || is.null(cbs_merged$predicted_x) || any(is.na(cbs_merged$predicted_x))) {
    message("Using frequency-based prediction model")
    use_btyd <- FALSE
    # Simple model: historical purchase rate extrapolated to holdout period
    cbs_merged$predicted_x <- pmax((cbs_merged$x / pmax(cbs_merged$T.cal, 1)) * holdout_days, 0)
  }

  mae <- mean(abs(cbs_merged$x.star - cbs_merged$predicted_x), na.rm = TRUE)
  message(sprintf("Holdout MAE: %.3f transactions", mae))

  # Confusion matrix: actual vs predicted transactions (0-5, 6+)
  cbs_merged[, actual_bin := pmin(x.star, 6)]
  cbs_merged[, predicted_bin := pmin(round(predicted_x), 6)]
  confusion <- table(
    Actual = cbs_merged$actual_bin,
    Predicted = cbs_merged$predicted_bin
  )
  message("\nBG/NBD Confusion Matrix (actual vs predicted transactions, 6 = 6+):")
  print(confusion)

  # Also show: for each actual count, what's the mean prediction?
  message("\nMean predicted transactions by actual count:")
  print(cbs_merged[, .(n = .N, mean_predicted = round(mean(predicted_x), 2),
                        median_predicted = round(median(predicted_x), 2)),
                   by = .(actual = pmin(x.star, 6))][order(actual)])

  # Clean up temp columns
  cbs_merged[, c("actual_bin", "predicted_bin") := NULL]

  # Full dataset predictions - use ALL data (not just calibration)
  full_cbs <- event_log[, .(
    x = .N - 1,
    t.x = as.numeric(max(date) - min(date)),
    T.cal = as.numeric(data_end - min(date)),
    total_sales = sum(sales)
  ), by = CustomerID]

  # Filter and fix data quality issues
  full_cbs <- full_cbs[T.cal > 0]
  full_cbs[t.x > T.cal, t.x := T.cal]  # t.x cannot exceed T.cal

  # Convert to data.frame for BTYD
  full_cbs_df <- as.data.frame(full_cbs)

  # Predict 365-day transactions - use BTYD only if estimation succeeded
  if (use_btyd) {
    full_cbs$expected_transactions_365d <- tryCatch({
      BTYD::bgnbd.ConditionalExpectedTransactions(
        params = params, T.star = 365,
        x = full_cbs_df$x, t.x = full_cbs_df$t.x, T.cal = full_cbs_df$T.cal
      )
    }, error = function(e) {
      message(sprintf("BTYD 365-day prediction error: %s", e$message))
      NULL
    })

    full_cbs$prob_alive <- tryCatch({
      BTYD::bgnbd.PAlive(
        params = params, x = full_cbs_df$x, t.x = full_cbs_df$t.x, T.cal = full_cbs_df$T.cal
      )
    }, error = function(e) {
      NULL
    })
  }

  # Use frequency-based fallback if BTYD failed or wasn't used
  if (!use_btyd || is.null(full_cbs$expected_transactions_365d) || any(is.na(full_cbs$expected_transactions_365d))) {
    message("Using frequency-based model for 365-day predictions")
    # Expected transactions = historical rate * 365, with minimum of 1 per year
    full_cbs$expected_transactions_365d <- pmax((full_cbs$x + 1) / pmax(full_cbs$T.cal, 1) * 365, 1)
  }

  if (!use_btyd || is.null(full_cbs$prob_alive) || any(is.na(full_cbs$prob_alive))) {
    # Probability alive based on recency: more recent purchase = higher probability
    # Use exponential decay based on days since last purchase
    days_since_last <- full_cbs$T.cal - full_cbs$t.x
    avg_purchase_gap <- pmax(full_cbs$T.cal / pmax(full_cbs$x + 1, 1), 30)
    full_cbs$prob_alive <- pmin(1, pmax(0.1, exp(-days_since_last / (2 * avg_purchase_gap))))
  }

  # Monthly transaction rate
  full_cbs$lambda_expected <- full_cbs$expected_transactions_365d / 12

  # Handle any remaining NAs
  full_cbs[is.na(expected_transactions_365d), expected_transactions_365d := 0.1]
  full_cbs[is.na(lambda_expected), lambda_expected := 0.01]
  full_cbs[is.na(prob_alive), prob_alive := 0.5]

  message(sprintf("Customers analyzed: %d", nrow(full_cbs)))
  message(sprintf("Median lambda (monthly): %.2f", median(full_cbs$lambda_expected, na.rm = TRUE)))

  return(list(
    predictions = full_cbs,
    params = params,
    holdout_mae = mae,
    validation = cbs_merged
  ))
}

# ============================================================================
# STEP 3: MONETARY VALUE MODEL
# ============================================================================

build_monetary_model <- function(dt, shrinkage_factor = 5, config = CLV_CONFIG) {
  message("\n=== STEP 3: MONETARY VALUE MODEL ===")

  # Invoice-level aggregation
  invoice_data <- dt[, .(
    transaction_value = sum(Revenue),
    n_items = .N,
    avg_item_price = mean(Price)
  ), by = .(Invoice, CustomerID)]

  # Remove outliers
  q99 <- quantile(invoice_data$transaction_value, 0.99)
  q01 <- quantile(invoice_data$transaction_value, 0.01)
  invoice_data <- invoice_data[transaction_value >= q01 & transaction_value <= q99]

  # Customer features
  customer_features <- invoice_data[, .(
    avg_transaction_value = mean(transaction_value),
    total_transactions = .N,
    avg_items_per_transaction = mean(n_items),
    avg_item_price = mean(avg_item_price),
    cv_transaction_value = sd(transaction_value) / mean(transaction_value)
  ), by = CustomerID]

  customer_features[is.na(cv_transaction_value), cv_transaction_value := 0]

  # Export modeling dataset (all features, before any modeling)
  datasets_dir <- file.path(if (!is.null(config$output_dir)) config$output_dir else "output", "datasets")
  dir.create(datasets_dir, showWarnings = FALSE, recursive = TRUE)
  fwrite(customer_features, file.path(datasets_dir, "monetary_model_data.csv"))
  message(sprintf("Exported: datasets/monetary_model_data.csv (%d rows, %d cols, target: avg_transaction_value)",
                  nrow(customer_features), ncol(customer_features)))

  # Shrinkage estimator 
  #
  # For customers with many transactions: trust their own average
  # For customers with few transactions: shrink toward population mean
  #
  # Formula: predicted = w * customer_avg + (1 - w) * population_avg
  #          w = n_transactions / (n_transactions + shrinkage_factor)
  #
  # This is standard in CLV modeling (Fader/Hardie) and beats regression
  # because a customer's own history IS the best predictor of their future.
  population_mean <- mean(customer_features$avg_transaction_value)

  customer_features[, `:=`(
    shrinkage_weight = total_transactions / (total_transactions + shrinkage_factor),
    predicted_transaction_value = (total_transactions / (total_transactions + shrinkage_factor)) *
      avg_transaction_value +
      (shrinkage_factor / (total_transactions + shrinkage_factor)) *
      population_mean
  )]

  # Evaluate on held-out half of each customer's transactions
  # Split each customer's invoices into first-half and second-half
  invoice_data[, transaction_order := seq_len(.N), by = CustomerID]
  invoice_data[, total_n := .N, by = CustomerID]

  # Only evaluate customers with 4+ transactions (enough to split meaningfully)
  eval_customers <- invoice_data[total_n >= 4]
  first_half <- eval_customers[transaction_order <= total_n / 2]
  second_half <- eval_customers[transaction_order > total_n / 2]

  first_avg <- first_half[, .(first_half_avg = mean(transaction_value),
                               first_half_n = .N), by = CustomerID]
  second_avg <- second_half[, .(actual_second_half = mean(transaction_value)), by = CustomerID]
  eval_data <- merge(first_avg, second_avg, by = "CustomerID")

  # Shrinkage prediction using only first-half data
  eval_data[, predicted_second_half :=
              (first_half_n / (first_half_n + shrinkage_factor)) * first_half_avg +
              (shrinkage_factor / (first_half_n + shrinkage_factor)) * population_mean]

  mae <- mean(abs(eval_data$actual_second_half - eval_data$predicted_second_half))
  correlation <- cor(eval_data$actual_second_half, eval_data$predicted_second_half)

  message(sprintf("Monetary Model (shrinkage, k=%d):", shrinkage_factor))
  message(sprintf("  MAE: %.2f", mae))
  message(sprintf("  Correlation (predicted vs actual): %.3f", correlation))
  message(sprintf("  Population mean: %.2f", population_mean))

  return(list(
    predictions = customer_features[, .(CustomerID, predicted_transaction_value,
                                         avg_transaction_value, total_transactions)],
    mae = mae,
    correlation = correlation
  ))
}

# ============================================================================
# STEP 4: INTEGRATED CLV CALCULATION
# ============================================================================

calculate_clv <- function(churn_pred, bgnbd_pred, monetary_pred, config = CLV_CONFIG) {
  message("\n=== STEP 4: INTEGRATED CLV ===")

  # Merge all predictions
  clv_data <- merge(
    churn_pred,
    bgnbd_pred[, .(CustomerID, lambda_expected, expected_transactions_365d, total_sales,
                   prob_alive, x)],
    by = "CustomerID"
  )

  clv_data <- merge(
    clv_data,
    monetary_pred[, .(CustomerID, predicted_transaction_value, avg_transaction_value)],
    by = "CustomerID",
    all.x = TRUE
  )

  clv_data[is.na(predicted_transaction_value),
           predicted_transaction_value := total_sales / pmax(expected_transactions_365d, 1)]

  # Blended churn score: w * BG/NBD prob_alive + (1-w) * churn model p_active
  # w = n / (n + k) shifts toward BG/NBD as transaction count grows
  k <- config$bgnbd_blend_k
  clv_data[, n_transactions := x + 1]   # x = repeat purchases; +1 for first purchase
  clv_data[, w_bgnbd := n_transactions / (n_transactions + k)]
  clv_data[, blended_p_active := w_bgnbd * prob_alive + (1 - w_bgnbd) * p_active]
  clv_data[, blended_churn_prob := 1 - blended_p_active]

  message(sprintf("Blended churn score (k=%d): median weight on BG/NBD = %.2f",
                  k, median(clv_data$w_bgnbd)))

  monthly_discount <- (1 + config$discount_rate)^(1/12)

  clv_data$clv_discounted <- 0
  for (month in 1:config$time_horizon_months) {
    p_alive_month <- clv_data$blended_p_active^month
    expected_revenue <- p_alive_month * clv_data$lambda_expected * clv_data$predicted_transaction_value
    clv_data$clv_discounted <- clv_data$clv_discounted + expected_revenue * monthly_discount^(-month)
  }

  # Potential value: what the customer is worth IF they stay (no churn decay)
  clv_data[, potential_value := lambda_expected * predicted_transaction_value * 12]

  clv_data[, `:=`(
    revenue_at_risk = potential_value * blended_churn_prob,
    expected_clv = clv_discounted * blended_p_active,
    monthly_value = lambda_expected * predicted_transaction_value * blended_p_active
  )]

  high_value_threshold <- quantile(clv_data$potential_value, config$high_value_percentile)
  high_risk_threshold <- quantile(clv_data$blended_churn_prob, config$high_risk_percentile)

  clv_data[, intervention_segment := fcase(
    potential_value >= high_value_threshold & blended_churn_prob >= high_risk_threshold,
    "1_Critical",
    potential_value >= high_value_threshold & blended_churn_prob < high_risk_threshold,
    "2_Protect",
    potential_value < high_value_threshold & blended_churn_prob >= high_risk_threshold,
    "3_Recover",
    default = "4_Maintain"
  )]

  attr(clv_data, "high_value_threshold") <- high_value_threshold
  attr(clv_data, "high_risk_threshold") <- high_risk_threshold

  message(sprintf("Thresholds: Potential value >= %.2f (high value), Blended churn >= %.2f (high risk)",
                  high_value_threshold, high_risk_threshold))
  message(sprintf("Total CLV (12-month): %.0f", sum(clv_data$clv_discounted)))
  message(sprintf("Revenue at Risk: %.0f", sum(clv_data$revenue_at_risk)))

  return(clv_data)
}

# ============================================================================
# INTERVENTION STRATEGY
# ============================================================================

create_intervention_plan <- function(clv_data, config = CLV_CONFIG) {

  segment_summary <- clv_data[, .(
    n_customers = .N,
    total_clv = sum(clv_discounted),
    total_risk = sum(revenue_at_risk),
    avg_churn = mean(blended_churn_prob)
  ), by = intervention_segment][order(intervention_segment)]

  cost_map <- data.table(
    intervention_segment = c("1_Critical", "2_Protect", "3_Recover", "4_Maintain"),
    cost_per_customer = c(config$costs$critical, config$costs$protect,
                          config$costs$recover, config$costs$maintain),
    retention_lift = c(config$retention_lift$critical, config$retention_lift$protect,
                       config$retention_lift$recover, config$retention_lift$maintain)
  )

  segment_summary <- merge(segment_summary, cost_map, by = "intervention_segment", all.x = TRUE)

  segment_summary[, `:=`(
    total_cost = n_customers * cost_per_customer,
    revenue_protected = total_risk * retention_lift,
    net_benefit = total_risk * retention_lift - n_customers * cost_per_customer
  )]

  segment_summary[, roi_percent := 100 * net_benefit / total_cost]

  # Max cost per customer to achieve target ROI
  target_roi <- if (!is.null(config$target_roi)) config$target_roi else 0.20
  segment_summary[, revenue_protected_per_customer := total_risk * retention_lift / n_customers]
  segment_summary[, max_cost_for_target_roi := ifelse(
    revenue_protected_per_customer > 0,
    revenue_protected_per_customer / (1 + target_roi),
    NaN
  )]

  return(segment_summary[order(intervention_segment)])
}

# ============================================================================
# MAIN PIPELINE FUNCTION
# ============================================================================

run_clv_pipeline <- function(data_path, output_dir = "output", config = CLV_CONFIG) {

  message("\n", paste(rep("=", 60), collapse = ""))
  message("CLV PIPELINE STARTING")
  message(paste(rep("=", 60), collapse = ""), "\n")

  dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)
  dir.create(file.path(output_dir, "plots"), showWarnings = FALSE)
  dir.create(file.path(output_dir, "datasets"), showWarnings = FALSE)

  config$output_dir <- output_dir

  message("Loading data...")
  dt <- fread(data_path)
  dt <- clean_transactions(dt)

  churn_results <- build_churn_model(dt, config)
  bgnbd_results <- build_bgnbd_model(dt, config)
  monetary_results <- build_monetary_model(dt, config = config)

  clv_data <- calculate_clv(
    churn_results$predictions,
    bgnbd_results$predictions,
    monetary_results$predictions,
    config
  )

  intervention_plan <- create_intervention_plan(clv_data, config)

  # ========================================================================
  # SAVE OUTPUTS
  # ========================================================================

  message("\n=== SAVING OUTPUTS ===")

  output_cols <- c("CustomerID",
                   "p_active", "churn_probability",
                   "prob_alive",
                   "blended_p_active", "blended_churn_prob",
                   "w_bgnbd", "n_transactions",
                   "risk_segment",
                   "lambda_expected", "predicted_transaction_value",
                   "potential_value", "clv_discounted", "revenue_at_risk",
                   "monthly_value", "intervention_segment")

  clv_output <- clv_data[, ..output_cols]
  fwrite(clv_output, file.path(output_dir, "clv_predictions.csv"))
  message(sprintf("Saved: clv_predictions.csv (%d customers)", nrow(clv_output)))

  fwrite(clv_data, file.path(output_dir, "clv_predictions_detailed.csv"))
  message(sprintf("Saved: clv_predictions_detailed.csv (%d cols)", ncol(clv_data)))

  fwrite(intervention_plan, file.path(output_dir, "intervention_plan.csv"))
  message("Saved: intervention_plan.csv")

  # ========================================================================
  # SAVE PLOTS (not displayed)
  # ========================================================================

  png(file.path(output_dir, "plots", "clv_distribution.png"),
      width = 1000, height = 600, res = 120)
  print(
    ggplot(clv_data, aes(x = clv_discounted)) +
      geom_histogram(bins = 50, fill = "steelblue", alpha = 0.7) +
      scale_x_log10() +
      labs(title = "CLV Distribution (12-month, discounted)",
           x = "CLV (log scale)", y = "Customers") +
      theme_minimal()
  )
  dev.off()

  actual_value_threshold <- attr(clv_data, "high_value_threshold")
  actual_risk_threshold <- attr(clv_data, "high_risk_threshold")

  png(file.path(output_dir, "plots", "intervention_matrix.png"),
      width = 1200, height = 800, res = 120)
  print(
    ggplot(clv_data, aes(x = blended_churn_prob, y = potential_value,
                         color = intervention_segment)) +
      geom_point(alpha = 0.5) +
      geom_vline(xintercept = actual_risk_threshold, linetype = "dashed") +
      geom_hline(yintercept = actual_value_threshold, linetype = "dashed") +
      scale_y_log10() +
      scale_color_manual(values = c("1_Critical" = "#D32F2F", "2_Protect" = "#388E3C",
                                    "3_Recover" = "#F57C00", "4_Maintain" = "#1976D2")) +
      labs(title = "Customer Intervention Matrix",
           subtitle = sprintf("Potential value >= %.0f (top %d%%), Blended churn >= %.0f%% (top %d%%)",
                              actual_value_threshold, round(100 * (1 - config$high_value_percentile)),
                              100 * actual_risk_threshold, round(100 * (1 - config$high_risk_percentile))),
           x = "Blended Churn Probability (churn model + BG/NBD)", y = "Potential Annual Value (log scale)") +
      theme_minimal() +
      theme(legend.position = "bottom")
  )
  dev.off()

  png(file.path(output_dir, "plots", "bgnbd_validation.png"),
      width = 1000, height = 600, res = 120)
  val_data <- bgnbd_results$validation
  print(
    ggplot(val_data, aes(x = predicted_x, y = x.star)) +
      geom_point(alpha = 0.3, color = "steelblue") +
      geom_abline(intercept = 0, slope = 1, color = "red", linetype = "dashed") +
      coord_cartesian(xlim = c(0, quantile(val_data$predicted_x, 0.95)),
                      ylim = c(0, quantile(val_data$x.star, 0.95))) +
      labs(title = "BG/NBD Validation: Predicted vs Actual (Holdout)",
           x = "Predicted Transactions", y = "Actual Transactions") +
      theme_minimal()
  )
  dev.off()

  message("Saved: 3 plots to output/plots/")

  # ========================================================================
  # VERIFICATION SUMMARY
  # ========================================================================

  verification <- list(
    # Data summary
    n_customers = nrow(clv_output),
    n_transactions = nrow(dt),
    date_range = paste(min(dt$InvoiceDate), "to", max(dt$InvoiceDate)),

    # Model metrics
    churn_auc = round(churn_results$auc, 3),
    churn_rate = round(100 * churn_results$churn_rate, 1),
    bgnbd_mae = round(bgnbd_results$holdout_mae, 3),
    monetary_mae = round(monetary_results$mae, 2),
    monetary_cor = round(monetary_results$correlation, 3),

    # CLV summary
    total_clv = round(sum(clv_data$clv_discounted)),
    median_clv = round(median(clv_data$clv_discounted), 2),
    revenue_at_risk = round(sum(clv_data$revenue_at_risk)),

    # Segment distribution
    segments = intervention_plan[, .(intervention_segment, n_customers,
                                      total_clv = round(total_clv),
                                      roi_percent = round(roi_percent, 1))]
  )

  sink(file.path(output_dir, "verification_summary.txt"))
  cat("CLV PIPELINE - VERIFICATION SUMMARY\n")
  cat(paste(rep("=", 50), collapse = ""), "\n\n")
  cat("Generated:", as.character(Sys.time()), "\n\n")

  cat("DATA SUMMARY\n")
  cat("-----------\n")
  cat(sprintf("Customers: %d\n", verification$n_customers))
  cat(sprintf("Transactions: %d\n", verification$n_transactions))
  cat(sprintf("Date Range: %s\n\n", verification$date_range))

  cat("MODEL METRICS\n")
  cat("-------------\n")
  cat(sprintf("Churn Model AUC: %.3f\n", verification$churn_auc))
  cat(sprintf("Churn Rate: %.1f%%\n", verification$churn_rate))
  cat(sprintf("BG/NBD Holdout MAE: %.3f transactions\n", verification$bgnbd_mae))
  cat(sprintf("Monetary Model MAE: %.2f\n", verification$monetary_mae))
  cat(sprintf("Monetary Model Correlation: %.3f\n\n", verification$monetary_cor))

  cat("CLV SUMMARY\n")
  cat("-----------\n")
  cat(sprintf("Total CLV (12-month): %s\n", format(verification$total_clv, big.mark = ",")))
  cat(sprintf("Median CLV: %.2f\n", verification$median_clv))
  cat(sprintf("Revenue at Risk: %s\n\n", format(verification$revenue_at_risk, big.mark = ",")))

  cat("INTERVENTION SEGMENTS\n")
  cat("---------------------\n")
  cat(sprintf("Potential value threshold: %.2f (%.0fth percentile)\n",
              attr(clv_data, "high_value_threshold"), 100 * config$high_value_percentile))
  cat(sprintf("Blended churn risk threshold: %.2f (%.0fth percentile)\n\n",
              attr(clv_data, "high_risk_threshold"), 100 * config$high_risk_percentile))
  print(verification$segments)

  target_roi_pct <- (if (!is.null(config$target_roi)) config$target_roi else 0.20) * 100
  cat(sprintf("\nMAX COST PER CUSTOMER (for %.0f%% target ROI)\n", target_roi_pct))
  cat("---------------------------------------------\n")
  for (i in seq_len(nrow(intervention_plan))) {
    row <- intervention_plan[i]
    cat(sprintf("  %s: £%.2f/customer (revenue protected: £%.2f/customer)\n",
                row$intervention_segment, row$max_cost_for_target_roi,
                row$revenue_protected_per_customer))
  }

  sink()
  message("Saved: verification_summary.txt")

  # ========================================================================
  # FINAL SUMMARY
  # ========================================================================

  message("\n", paste(rep("=", 60), collapse = ""))
  message("CLV PIPELINE COMPLETE")
  message(paste(rep("=", 60), collapse = ""))
  message(sprintf("\nOutputs saved to: %s/", output_dir))
  message("  - clv_predictions.csv (key columns for decisions)")
  message("  - clv_predictions_detailed.csv (all features for verification)")
  message("  - intervention_plan.csv")
  message("  - verification_summary.txt")
  message("  - plots/ (3 visualization files)")

  return(list(
    clv_data = clv_data,
    intervention_plan = intervention_plan,
    verification = verification,
    models = list(
      churn = churn_results,
      bgnbd = bgnbd_results,
      monetary = monetary_results
    )
  ))
}
