# customer-lifetime-value

# CLV Core Pipeline

A streamlined Customer Lifetime Value prediction pipeline combining churn prediction, transaction frequency (BG/NBD), and monetary value models.

## Quick Start

```r
source("src/clv_core.R")
results <- run_clv_pipeline("data/your_transactions.csv")
```

## Required Data Format

Your CSV must have these columns:

- `CustomerID` (or `Customer ID`)
- `InvoiceDate` - timestamp
- `Invoice` - transaction ID
- `Quantity` - units purchased
- `Price` - unit price

## Outputs

The pipeline produces **only 4 files** in the `output/` directory:

| File                       | Description                                         |
| -------------------------- | --------------------------------------------------- |
| `clv_predictions.csv`      | Main results: CLV, churn prob, segment per customer |
| `intervention_plan.csv`    | ROI analysis by intervention segment                |
| `verification_summary.txt` | Key metrics for quick verification                  |
| `plots/`                   | 3 saved visualizations (not displayed during run)   |

## Configuration

Edit the `CLV_CONFIG` object at the top of `src/clv_core.R`:

```r
CLV_CONFIG <- list(
  holdout_months = 6,           # Validation period
  discount_rate = 0.10,         # Annual discount rate
  time_horizon_months = 12,     # CLV prediction horizon
  high_value_percentile = 0.75, # Top 25% = high value
  high_risk_percentile = 0.50,  # Top 50% by blended churn = high risk
  bgnbd_blend_k = 5,            # Churn/BG-NBD blend crossover (50/50 at k transactions)
  costs = list(critical = 2000, protect = 500, recover = 100, maintain = 20)
)
```

## Intervention Segments

Segmentation uses a **blended churn probability** that combines the logistic regression churn model with BG/NBD's `prob_alive`, weighted by each customer's transaction count. Customers with more history get more weight from BG/NBD; sparse customers lean on the churn model.

| Segment    | Description                        | Recommended Action          |
| ---------- | ---------------------------------- | --------------------------- |
| 1_Critical | High CLV + High Blended Churn Risk | Immediate personal outreach |
| 2_Protect  | High CLV + Low Risk                | VIP loyalty programs        |
| 3_Recover  | Low CLV + High Risk                | Automated win-back          |
| 4_Maintain | Low CLV + Low Risk                 | Standard marketing          |

## Verification

Quick checks:

1. Churn AUC should be > 0.65
2. BG/NBD MAE should be < 1 transaction
3. CLV should correlate with historical revenue (r > 0.3)

## Project Structure

```
.
├── src/
│   └── clv_core.R              # Complete pipeline (single file)
├── output/                     # Results (created on first run)
│   ├── clv_predictions.csv
│   ├── intervention_plan.csv
│   ├── verification_summary.txt
│   └── plots/
├── data/
│   └── your_transactions.csv
├── VERIFICATION_GUIDE.md       # Manual testing guide
└── archive/                    # Previous full pipeline (reference)
```

## Dependencies

```r
install.packages(c("data.table", "BTYD", "caret", "pROC", "ggplot2", "lubridate"))
```
