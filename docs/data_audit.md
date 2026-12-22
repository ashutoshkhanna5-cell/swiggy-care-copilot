# Data Audit (Part A)

## Raw orders
- Shape: 4080 rows x 21 columns
- Fully duplicated rows: 80
- Python 3.12.3, NumPy 1.26.4, pandas 2.2.3

## Columns, types and missing values

| column               | dtype   |   missing |
|:---------------------|:--------|----------:|
| order_id             | object  |         0 |
| customer_id          | object  |         0 |
| order_date           | object  |         0 |
| order_hour           | int64   |         0 |
| city                 | object  |         0 |
| city_tier            | object  |         0 |
| cuisine_category     | object  |         0 |
| membership_level     | object  |         0 |
| payment_mode         | object  |         0 |
| weather              | object  |         0 |
| items_count          | int64   |         0 |
| order_value_inr      | int64   |         0 |
| delivery_distance_km | float64 |         0 |
| promised_eta_min     | int64   |         0 |
| actual_delivery_min  | int64   |         0 |
| restaurant_rating    | float64 |       169 |
| customer_age         | float64 |       195 |
| customer_tenure_days | int64   |         0 |
| orders_last_90d      | int64   |         0 |
| avg_order_value_inr  | int64   |         0 |
| refund_requested     | int64   |         0 |

## Numeric summary (describe)

| statistic   |   order_hour |   items_count |   order_value_inr |   delivery_distance_km |   promised_eta_min |   actual_delivery_min |   restaurant_rating |   customer_age |   customer_tenure_days |   orders_last_90d |   avg_order_value_inr |   refund_requested |
|:------------|-------------:|--------------:|------------------:|-----------------------:|-------------------:|----------------------:|--------------------:|---------------:|-----------------------:|------------------:|----------------------:|-------------------:|
| count       |      4080    |       4080    |           4080    |                4080    |            4080    |               4080    |             3911    |        3885    |                4080    |           4080    |               4080    |            4080    |
| mean        |        17.28 |          3.59 |            397.34 |                   4.13 |              36.51 |                 50.96 |                4.08 |          40.8  |                 557.57 |             10.91 |                370.72 |               0.11 |
| std         |         3.78 |          1.58 |            370.4  |                   2.37 |               9.92 |                 18.84 |                0.49 |          13.89 |                 293.42 |              5.78 |                184.17 |               0.31 |
| min         |        10    |          1    |             95    |                   0.4  |              15    |                 13    |                2.5  |          18    |                   3    |              1    |                156    |               0    |
| 25%         |        14    |          2    |            244.75 |                   2.4  |              29    |                 39    |                3.7  |          28    |                 417.75 |              5    |                262    |               0    |
| 50%         |        18    |          3    |            312    |                   3.7  |              35    |                 49    |                4.1  |          41    |                 588    |             13    |                298.5  |               0    |
| 75%         |        20    |          5    |            430    |                   5.4  |              42    |                 59    |                4.4  |          53    |                 755    |             15    |                355    |               0    |
| max         |        23    |          9    |           8874    |                  14    |              80    |                290    |                5    |          65    |                1309    |             22    |                963    |               1    |

## Cleaning choices
- Exact duplicate rows were removed keeping the first occurrence, leaving 4000 rows.
- `order_date` was converted to datetime with the explicit format %d-%m-%Y.
- Missing `restaurant_rating` (169 in raw) was filled with the median. Median suits a rating because it is not pulled by extreme values and keeps a typical rating.
- Missing `customer_age` (195 in raw) was filled with the median. Median suits age because age is skewed by a few older customers and the median is a typical customer age.
- `is_high_value_order` flags order_value_inr outliers by the IQR rule instead of deleting them. Deleting them would be wrong here because high-value orders are real orders a care team still has to handle, and removing them would bias the refund model. Flagged rows: 410.
- Cleaned data: 4000 rows, 0 missing values, 4000 unique order_id values.

## Feature choices
- Distance band edges: [0, 2, 4, 6, 9, 15] with labels ['0-2 km', '2-4 km', '4-6 km', '6-9 km', '9-15 km']. Every row lands in a band: 0 missing bands.
- `membership_level_code` uses Basic=0, Silver=1, Gold=2. An alphabetical integer encoding would be wrong because alphabetically Basic, Gold, Silver would put Gold below Silver. That would tell the model Silver is higher than Gold, which is the opposite of the real order.
- Scaling is not done in `build_features`. It is done inside modelling on the training part only, so test rows never influence the scaler mean or standard deviation. This keeps the test set honest. Known simplification: the cleaning medians and the segmentation statistics in Parts A and B are computed on all rows by design, as the brief allows.
- Feature table shape: 4000 rows x 40 columns.
