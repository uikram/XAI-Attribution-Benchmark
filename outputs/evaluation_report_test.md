# Evaluation report

## Run environment

- **device**: cuda:0 (NVIDIA RTX A5000)
- **seed**: 42
- **deterministic**: True
- **python**: 3.12.11
- **platform**: Linux 4.15.0-213-generic (x86_64)
- **torch**: 2.6.0+cu124
- **numpy**: 2.5.5
- **scikit-learn**: 1.9.1

## Headline metrics

| model | split | samples | accuracy | balanced_accuracy | precision_weighted | recall_weighted | f1_weighted | f1_macro | top2_accuracy | macro_roc_auc | macro_average_precision | cross_entropy | cohen_kappa | matthews_corrcoef | latency_ms_per_image | throughput_images_per_second |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Simple CNN | test | 5000 | 0.8000 | 0.8000 | 0.8024 | 0.8000 | 0.8004 | 0.8004 | 0.9398 | 0.9591 | 0.8782 | 0.5305 | 0.7500 | 0.7504 | 0.6520 | 1365.2500 |
| Complex CNN | test | 5000 | 0.8820 | 0.8820 | 0.8815 | 0.8820 | 0.8811 | 0.8811 | 0.9674 | 0.9846 | 0.9514 | 0.3244 | 0.8525 | 0.8528 | 2.3928 | 6066.2200 |


## Per-class metrics

| model | class | support | accuracy | precision | recall | f1 | roc_auc |
|---|---|---:|---:|---:|---:|---:|---:|
| Simple CNN | Airplane | 1000 | 0.8460 | 0.8468 | 0.8460 | 0.8464 | 0.9755 |
| Simple CNN | Automobile | 1000 | 0.8940 | 0.9501 | 0.8940 | 0.9212 | 0.9945 |
| Simple CNN | Bird | 1000 | 0.6690 | 0.7311 | 0.6690 | 0.6987 | 0.9210 |
| Simple CNN | Cat | 1000 | 0.7770 | 0.7201 | 0.7770 | 0.7475 | 0.9441 |
| Simple CNN | Deer | 1000 | 0.8140 | 0.7636 | 0.8140 | 0.7880 | 0.9604 |
| Complex CNN | Airplane | 1000 | 0.8880 | 0.9015 | 0.8880 | 0.8947 | 0.9901 |
| Complex CNN | Automobile | 1000 | 0.9940 | 0.9476 | 0.9940 | 0.9702 | 0.9994 |
| Complex CNN | Bird | 1000 | 0.8020 | 0.8372 | 0.8020 | 0.8192 | 0.9716 |
| Complex CNN | Cat | 1000 | 0.8190 | 0.8759 | 0.8190 | 0.8465 | 0.9764 |
| Complex CNN | Deer | 1000 | 0.9070 | 0.8453 | 0.9070 | 0.8751 | 0.9852 |


### Classification report - Simple CNN (test split)

```
              precision    recall  f1-score   support

    Airplane     0.8468    0.8460    0.8464      1000
  Automobile     0.9501    0.8940    0.9212      1000
        Bird     0.7311    0.6690    0.6987      1000
         Cat     0.7201    0.7770    0.7475      1000
        Deer     0.7636    0.8140    0.7880      1000

    accuracy                         0.8000      5000
   macro avg     0.8024    0.8000    0.8004      5000
weighted avg     0.8024    0.8000    0.8004      5000
```

### Classification report - Complex CNN (test split)

```
              precision    recall  f1-score   support

    Airplane     0.9015    0.8880    0.8947      1000
  Automobile     0.9476    0.9940    0.9702      1000
        Bird     0.8372    0.8020    0.8192      1000
         Cat     0.8759    0.8190    0.8465      1000
        Deer     0.8453    0.9070    0.8751      1000

    accuracy                         0.8820      5000
   macro avg     0.8815    0.8820    0.8811      5000
weighted avg     0.8815    0.8820    0.8811      5000
```

## Figures

- `confusion_matrices_test.png`
- `roc_curves_test.png`
- `precision_recall_test.png`
- `per_class_metrics_test.png`

---

All numbers in this report were produced by the run that wrote it; none are copied from a previous run or from the literature.
