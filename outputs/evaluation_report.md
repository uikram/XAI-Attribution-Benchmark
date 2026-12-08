# Evaluation report

## Run environment

- **device**: cpu (2 cores, 2 torch threads)
- **seed**: 42
- **deterministic**: True
- **python**: 3.13.18
- **platform**: Linux 6.18.44-fc-v1300 (x86_64)
- **torch**: 2.9.1+cpu
- **numpy**: 2.5.3
- **scikit-learn**: 1.9.1

## Headline metrics

| model | split | samples | accuracy | balanced_accuracy | precision_weighted | recall_weighted | f1_weighted | f1_macro | top2_accuracy | macro_roc_auc | macro_average_precision | cross_entropy | cohen_kappa | matthews_corrcoef | latency_ms_per_image | throughput_images_per_second |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Simple CNN | test | 5000 | 0.8000 | 0.8000 | 0.8024 | 0.8000 | 0.8004 | 0.8004 | 0.9398 | 0.9591 | 0.8782 | 0.5305 | 0.7500 | 0.7504 | 0.5753 | 3993.1700 |
| Complex CNN | test | 5000 | 0.8820 | 0.8820 | 0.8815 | 0.8820 | 0.8811 | 0.8811 | 0.9674 | 0.9846 | 0.9514 | 0.3244 | 0.8525 | 0.8528 | 4.4424 | 370.8900 |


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
| Complex CNN | Deer | 1000 | 0.9070 | 0.8453 | 0.9070 | 0.8751 | 0.9851 |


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

## Explanation faithfulness

Deletion AUC is lower-is-better; insertion AUC is higher-is-better. Both are mean target-class probability under progressive perturbation, averaged over the sampled images.

| model | method | images | deletion_auc | deletion_sd | insertion_auc | insertion_sd |
|---|---|---:|---:|---:|---:|---:|
| Simple CNN | Grad-CAM | 50 | 0.6094 | 0.2386 | 0.6616 | 0.1972 |
| Simple CNN | Grad-CAM++ | 50 | 0.6212 | 0.2326 | 0.6409 | 0.2217 |
| Simple CNN | Integrated Gradients | 50 | 0.5944 | 0.2460 | 0.6259 | 0.2237 |
| Simple CNN | LIME | 50 | 0.6150 | 0.2341 | 0.6570 | 0.2093 |
| Simple CNN | SHAP (expected gradients) | 50 | 0.5168 | 0.2615 | 0.6826 | 0.2415 |
| Simple CNN | RISE | 50 | 0.5300 | 0.2428 | 0.7129 | 0.2145 |
| Complex CNN | Grad-CAM | 50 | 0.5573 | 0.2071 | 0.7311 | 0.2015 |
| Complex CNN | Grad-CAM++ | 50 | 0.6039 | 0.2061 | 0.7049 | 0.1679 |
| Complex CNN | Integrated Gradients | 50 | 0.5678 | 0.2295 | 0.6811 | 0.2184 |
| Complex CNN | LIME | 50 | 0.6188 | 0.1982 | 0.7513 | 0.1772 |
| Complex CNN | SHAP (expected gradients) | 50 | 0.5385 | 0.2376 | 0.7020 | 0.2181 |
| Complex CNN | RISE | 50 | 0.4773 | 0.2179 | 0.8209 | 0.1579 |


## Explanation generation time

| model | method | runs | mean_seconds | median_seconds | max_seconds |
|---|---|---:|---:|---:|---:|
| Simple CNN | gradcam | 6 | 0.0013 | 0.0012 | 0.0020 |
| Simple CNN | gradcam_pp | 6 | 0.0011 | 0.0010 | 0.0014 |
| Simple CNN | integrated_gradients | 6 | 0.0283 | 0.0206 | 0.0706 |
| Simple CNN | lime | 6 | 0.1826 | 0.1762 | 0.2136 |
| Simple CNN | shap | 6 | 0.1199 | 0.1138 | 0.1526 |
| Simple CNN | rise | 6 | 0.2357 | 0.2320 | 0.2919 |
| Complex CNN | gradcam | 6 | 0.0074 | 0.0073 | 0.0089 |
| Complex CNN | gradcam_pp | 6 | 0.0069 | 0.0066 | 0.0088 |
| Complex CNN | integrated_gradients | 6 | 0.3112 | 0.3068 | 0.3363 |
| Complex CNN | lime | 6 | 2.4233 | 2.4544 | 2.5366 |
| Complex CNN | shap | 6 | 1.7037 | 1.6938 | 1.8420 |
| Complex CNN | rise | 6 | 4.5799 | 4.5279 | 4.9023 |


## Figures

- `class_visualisations.png`
- `comparison_complex_cnn.png`
- `comparison_simple_cnn.png`
- `confusion_matrices_test.png`
- `faithfulness_complex_cnn.png`
- `faithfulness_simple_cnn.png`
- `gradcam_complex_cnn.png`
- `gradcam_pp_complex_cnn.png`
- `gradcam_pp_simple_cnn.png`
- `gradcam_simple_cnn.png`
- `integrated_gradients_complex_cnn.png`
- `integrated_gradients_simple_cnn.png`
- `lime_complex_cnn.png`
- `lime_segments_complex_cnn.png`
- `lime_segments_simple_cnn.png`
- `lime_simple_cnn.png`
- `per_class_metrics_test.png`
- `precision_recall_test.png`
- `rise_complex_cnn.png`
- `rise_simple_cnn.png`
- `roc_curves_test.png`
- `sample_images.png`
- `shap_complex_cnn.png`
- `shap_simple_cnn.png`
- `timing.png`
- `training_curves.png`

---

All numbers in this report were produced by the run that wrote it; none are copied from a previous run or from the literature.
