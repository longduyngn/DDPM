# CIFAR-10: DDPM vs DCGAN (same src/metrics.py setting: 50k fake, 50k real, 5k for memorization)

| metric | DCGAN | DDPM linear | DDPM cosine |
|---|---|---|---|
| frechet_inception_distance | 24.83 | 8.352 | 5.745 |
| test_fid | 27.01 | 10.38 | 7.787 |
| inception_score_mean | 7.109 | 8.415 | 8.903 |
| kernel_inception_distance_mean | 0.01698 | 0.00717 | 0.004534 |
| precision | 0.8074 | 0.6552 | 0.6604 |
| recall | 0.1507 | 0.5562 | 0.5886 |
| density | 0.5342 | 0.8692 | 0.9041 |
| coverage | 0.4431 | 0.828 | 0.8749 |
| modes_covered_100 | 0.98 | 0.99 | 0.98 |
| mode_entropy_norm_100 | 0.8989 | 0.9664 | 0.9757 |
| mode_kl_100 | 0.4918 | 0.1082 | 0.06518 |
| feat_diversity_ratio | 1.031 | 1 | 1.001 |
| mem_pixel_d1_mean | 6.867 | 9.78 | 9.669 |
| test_baseline_pixel_d1_mean | 9.073 | 9.073 | 9.073 |
| mem_pixel_ratio_mean | 0.9704 | 0.9744 | 0.9734 |
| mem_feature_d1_mean | 14 | 12.58 | 12.45 |
| test_baseline_feature_d1_mean | 11.79 | 11.8 | 11.8 |
| mem_feature_ratio_mean | 0.98 | 0.9774 | 0.9771 |
| samples_per_sec | 3312 | 26.37 | 26.37 |
| nfe | 1 | 100 | 100 |
| num_fake | 5e+04 | 5e+04 | 5e+04 |
