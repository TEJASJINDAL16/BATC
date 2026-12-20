# BATC Lab Stage 5B subgroup diagnostics

This report summarizes subgroup-level review behavior using the verified prediction and trust artifacts. It is descriptive only and does not imply that a group is unfairly treated or that any observed association is causal.

- Small groups are flagged when n < 30 and should be interpreted cautiously.
- Metrics are undefined when a denominator is zero or when protected attributes are missing.
- Test-set findings are exploratory because the holdout set has already been inspected.

## LFD and classification-error association
- Valid LFD coverage: 0.978 (19113 / 19537)
- Missing LFD fraction: 0.022
- Correlation between LFD and classification errors: 0.256
- Mean error-rate gap between higher-LFD and lower-LFD rows: undefined because valid LFD coverage is too sparse or non-informative.

## Sex subgroup diagnostics
### test
group,n_samples,error_rate,reject_rate,review_rate,accept_rate,accept_error_rate,small_group
Female,3252,0.06734317343173432,0.0550430504305043,0.8041205412054121,0.14083640836408365,0.10698689956331878,False
Male,6517,0.1727788859904864,0.11078717201166181,0.6312720576952585,0.2243363510817861,0.1997264021887825,False


### validation
group,n_samples,error_rate,reject_rate,review_rate,accept_rate,accept_error_rate,small_group
Female,3230,0.06470588235294118,0.047987616099071206,0.8111455108359134,0.14086687306501547,0.12307692307692308,False
Male,6538,0.17528296115019884,0.10844294891404099,0.6197613949219944,0.2404405016824717,0.19529262086513996,False


- Max absolute error-rate gap across groups with n >= 30: 0.111 absolute points.

## Race subgroup diagnostics
### test
group,n_samples,error_rate,reject_rate,review_rate,accept_rate,accept_error_rate,small_group
Amer-Indian-Eskimo,88,0.045454545454545456,0.03409090909090909,0.7727272727272727,0.17045454545454544,0.2,False
Asian-Pac-Islander,328,0.11585365853658537,0.07926829268292683,0.7073170731707317,0.20426829268292682,0.19402985074626866,False
Black,938,0.08635394456289978,0.07142857142857142,0.7782515991471215,0.1439232409381663,0.1111111111111111,False
Other,89,0.06741573033707865,0.056179775280898875,0.7528089887640449,0.1797752808988764,0.125,False
White,8326,0.14604852269997598,0.09608455440787893,0.6764352630314677,0.2026183041076147,0.1825726141078838,False


### validation
group,n_samples,error_rate,reject_rate,review_rate,accept_rate,accept_error_rate,small_group
Amer-Indian-Eskimo,107,0.12149532710280374,0.056074766355140186,0.6728971962616822,0.2523364485981308,0.1111111111111111,False
Asian-Pac-Islander,291,0.22336769759450173,0.09278350515463918,0.7079037800687286,0.1958762886597938,0.24561403508771928,False
Black,931,0.07518796992481203,0.06659505907626208,0.7862513426423201,0.1439312567132116,0.08208955223880597,False
Other,75,0.05333333333333334,0.08,0.76,0.16,0.25,False
White,8364,0.14383070301291248,0.09122429459588713,0.6701339072214252,0.2148493543758967,0.18475236505286588,False


- Max absolute error-rate gap across groups with n >= 30: 0.178 absolute points.

## Limitations
- These subgroup comparisons are purely diagnostic. They do not establish causation or fairness guarantees.
- Confidence intervals are approximate binomial intervals and should be interpreted alongside small-group warnings.
- Missing LFD values are excluded from the association analysis; this affects the representativeness of the descriptive pattern.
