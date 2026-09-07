# DebiasFirst: LLM-based Listwise Reranking under the Effect of Positional Bias

Code for the paper [**LLM-based Listwise Reranking under the Effect of Positional Bias**](https://arxiv.org/abs/2604.03642).

> LLM-based listwise passage reranking has attracted attention for its effectiveness in
> ranking candidate passages. However, these models suffer from positional bias, where
> passages positioned towards the end of the input are less likely to be moved to top
> positions in the ranking. We hypothesize that there are two primary sources of positional
> bias: (1) architectural bias inherent in LLMs and (2) the imbalanced positioning of
> relevant documents. To address this, we propose DebiasFirst, a method that integrates
> positional calibration and position-aware data augmentation during fine-tuning. Positional
> calibration uses inverse propensity scoring to adjust for positional bias by re-weighting
> the contributions of different positions in the loss function when training. Position-aware
> augmentation augments training data to ensure that each passage appears equally across
> varied positions in the input list. This approach markedly enhances both effectiveness and
> robustness to the original ranking across diverse first-stage retrievers, reducing the
> dependence of NDCG@10 performance on the position of relevant documents. DebiasFirst also
> complements the inference-stage debiasing methods, offering a practical solution for
> mitigating positional bias in reranking.

## Repository layout

```
DebiasFirst/
├── bash/
│   ├── training/            # run_train_joint.sh
│   ├── inference/           # Table 1 / Table 2 rerank scripts
│   └── ips/                 # IPS propensity estimation
└── llm-reranker/
    ├── scripts/
    └── train_configs/       # deepspeed / accelerate configs
```

## Setup

```bash
conda create -n debiasfirst python=3.10 && conda activate debiasfirst
pip install -r requirements.txt
```

## Pipeline

1. **IPS propensity estimation** — `bash/ips/run_ips_rerank_shuffles.sh`,
   `bash/ips/run_calculate_ips.sh`
2. **Training** — `bash/training/run_train_joint.sh`
3. **Inference** — `bash/inference/*.sh`

## Citation

```bibtex
@article{qiao2026debiasfirst,
  title   = {LLM-based Listwise Reranking under the Effect of Positional Bias},
  author  = {Qiao, Jingfen and Huang, Jin and Ma, Xinyu and Wang, Shuaiqiang and
             Yin, Dawei and Kanoulas, Evangelos and Yates, Andrew},
  journal = {arXiv preprint arXiv:2604.03642},
  year    = {2026}
}
```

## Acknowledgements

[FIRST](https://github.com/gangiswag/llm-reranker) ·
[RankLLM](https://github.com/castorini/rank_llm) ·
[Tevatron](https://github.com/texttron/tevatron)
