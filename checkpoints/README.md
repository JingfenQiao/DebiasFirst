Download the three models from the Hub:

```bash
huggingface-cli download HuggingFaceH4/zephyr-7b-beta --local-dir checkpoints/zephyr-7b-beta
huggingface-cli download rryisthebest/First_Model     --local-dir checkpoints/first_model
huggingface-cli download JFJFJFen/DebiasFirst-Zephyr7B \
    --local-dir checkpoints/joint_ips_weighted_double_unbiased_shuffle3_without_original_ips_pi_multi_pj_ri_plus_rj/step_900
```