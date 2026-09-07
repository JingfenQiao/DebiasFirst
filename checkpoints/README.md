# checkpoints/ — models (not committed)

Expected layout once populated:

```
checkpoints/
├── zephyr-7b-beta/                    # base model  (HF: HuggingFaceH4/zephyr-7b-beta)
├── first_model/                       # FIRST baseline (HF: rryisthebest/First_Model)
└── joint_ips_weighted_double_unbiased_shuffle3_without_original_ips_pi_multi_pj_ri_plus_rj/
    └── step_900/                      # the released DebiasFirst model (~13 GB)
        ├── config.json, generation_config.json
        ├── model-0000{1,2,3}-of-00003.safetensors, model.safetensors.index.json
        └── tokenizer.json, tokenizer.model, tokenizer_config.json, special_tokens_map.json
```

Download the three models from the Hub:

```bash
huggingface-cli download HuggingFaceH4/zephyr-7b-beta --local-dir checkpoints/zephyr-7b-beta
huggingface-cli download rryisthebest/First_Model     --local-dir checkpoints/first_model
huggingface-cli download JFJFJFen/DebiasFirst-Zephyr7B \
    --local-dir checkpoints/joint_ips_weighted_double_unbiased_shuffle3_without_original_ips_pi_multi_pj_ri_plus_rj/step_900
```

DebiasFirst can also be re-trained from scratch with `bash/training/run_train_joint.sh`
(base model + training data required).
