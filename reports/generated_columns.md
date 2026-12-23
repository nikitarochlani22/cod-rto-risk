# Generated columns (orders_logged.parquet)

| Column | Role |
|---|---|
| order_id | id |
| customer_id | id |
| order_ts | input |
| account_created | input |
| device_id | input |
| guest_checkout | input |
| phone_valid | input |
| address | input |
| typed_pincode | input |
| city | input |
| state | input |
| category | input |
| first_item_id | input |
| num_items | input |
| multi_size | input |
| order_value | input |
| discount_pct | input |
| coupon_used | input |
| utm_source | input |
| payment_method | input |
| courier | input |
| warehouse | input |
| distance_km | input |
| promised_days | input |
| final_status | label |
| is_rto | label |
| outcome_known_at | label_timing |
| delivery_attempts | leakage_trap |
| rto_reason | leakage_trap |

Roles: `input` = known at checkout, usable as a feature; `label` = target; `label_timing` = when the label became known (for point-in-time history only); `leakage_trap` = known only after dispatch, never a model input.

Hidden truth (customer type, address type, pincode typo, p_true, potential outcomes, policy flags, abandoned orders) is only in orders_oracle.parquet.
