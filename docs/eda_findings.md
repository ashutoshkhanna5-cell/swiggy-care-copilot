# EDA Findings (Part A)

## (a) Five-number summary

| column               |   min |    Q1 |   median |    Q3 |   max |   skew |
|:---------------------|------:|------:|---------:|------:|------:|-------:|
| order_value_inr      |  95   | 245   |    311   | 429   |  8874 | 12.594 |
| delivery_distance_km |   0.4 |   2.4 |      3.7 |   5.4 |    14 |  1.065 |
| actual_delivery_min  |  13   |  39   |     49   |  59   |   290 |  2.599 |
| restaurant_rating    |   2.5 |   3.8 |      4.1 |   4.4 |     5 | -0.144 |

Most skewed column: order_value_inr. It is most skewed because its maximum is far above its Q3 and median, so a small number of very large values pull the distribution to the right.

## (b) Outliers by 1.5 x IQR rule

| column               |   lower_fence |   upper_fence |   outliers |
|:---------------------|--------------:|--------------:|-----------:|
| order_value_inr      |         -31   |         705   |        410 |
| delivery_distance_km |          -2.1 |           9.9 |        105 |
| actual_delivery_min  |           9   |          89   |        105 |
| restaurant_rating    |           2.9 |           5.3 |         23 |

## (c) Correlation with refund_requested (sorted by absolute value)

| column               |   correlation_with_refund |
|:---------------------|--------------------------:|
| actual_delivery_min  |                    0.3323 |
| restaurant_rating    |                   -0.12   |
| order_hour           |                    0.0784 |
| items_count          |                    0.0503 |
| avg_order_value_inr  |                    0.0366 |
| orders_last_90d      |                   -0.0364 |
| is_high_value_order  |                    0.022  |
| customer_tenure_days |                   -0.0175 |
| delivery_distance_km |                    0.0161 |
| promised_eta_min     |                    0.0143 |
| customer_age         |                   -0.0072 |
| order_value_inr      |                    0.0032 |

## (d) Refund rate by group

### By city_tier

| city_tier   |   count |   refund_rate_percent |
|:------------|--------:|----------------------:|
| Metro       |    3183 |                 10.05 |
| Tier-2      |     817 |                 13.1  |

### By payment_mode

| payment_mode     |   count |   refund_rate_percent |
|:-----------------|--------:|----------------------:|
| Card             |     743 |                 10.77 |
| Cash on Delivery |     694 |                 12.1  |
| UPI              |    2157 |                 10.06 |
| Wallet           |     406 |                 11.33 |

### By weather

| weather   |   count |   refund_rate_percent |
|:----------|--------:|----------------------:|
| Clear     |    3230 |                  9.72 |
| Rain      |     770 |                 14.68 |

Overall refund rate: 10.675 percent (427 of 4000 orders).
