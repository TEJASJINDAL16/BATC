# BATC Lab Stage 6 dual-queue review strategy

This comparison keeps the existing BATC implementation unchanged and adds an experimental 50/50 split between an error-priority queue and a fairness-priority queue. The test holdout remains exploratory and is not used to tune the design.

- Error-priority queue: rank by 1 - confidence
- Fairness-priority queue: rank by LFD
- Allocation: half of each review budget to each queue, deduplicated overlaps, then deterministic fill until the exact total budget is reached.
- Valid rows used for the fair comparison: 19113 / 19537
- Only rows with valid confidence, uncertainty, CTS, and LFD scores are used in the fair comparison.

## Fixed-budget results
method,budget_fraction,n_valid_rows,n_selected,selected_fraction,error_capture_rate,review_precision,lift_over_random,mean_lfd_selected,selected_high_lfd_fraction,queue_error_slots,queue_fair_slots,n_missing_rows,n_total_rows,valid_score_coverage
dual_queue,0.05,19113,956,0.05001831214356721,0.05067698259187621,0.13702928870292888,1.013168586065408,0.12638013505807907,0.25313807531380755,478,478,424,19537,0.9782975891897425
dual_queue,0.1,19113,1911,0.09998430387694239,0.09787234042553192,0.13239141810570382,0.97887705000167,0.1242911447253429,0.2553636839351125,956,955,424,19537,0.9782975891897425
dual_queue,0.2,19113,3823,0.2000209281640768,0.19729206963249515,0.13340308658121894,0.9863571349426837,0.1284285206256295,0.25895893277530735,1912,1911,424,19537,0.9782975891897425
dual_queue,0.3,19113,5734,0.3000052320410192,0.2943907156673114,0.1327171259155912,0.9812852718083925,0.1293240851320465,0.2614230903383328,2867,2867,424,19537,0.9782975891897425


## Limitations
- This is a fixed experimental allocation, not an optimized or fairness-guaranteed policy.
- The comparison is descriptive only; it does not establish that a two-priority strategy improves BATC or fairness outcomes.
- Missing scores are excluded to keep evaluation comparable; the reported missingness should be considered when interpreting the results.
