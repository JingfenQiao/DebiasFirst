import os
import torch
import time
import logging
import json
import math
import argparse
from tqdm import tqdm
from functools import partial
import random
import numpy as np
import bitsandbytes as bnb

import transformers
from torch import nn
from transformers.trainer_pt_utils import get_parameter_names
import datasets
from datasets import load_dataset
from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, get_scheduler, CONFIG_MAPPING
from torch.utils.data import DataLoader, Dataset

from rerank_llm import evaluate_results
from beir.retrieval.evaluation import EvaluateRetrieval
from beir.datasets.data_loader import GenericDataLoader

from utils.loss import lambdarank, listNet, rank_net, rank_net_with_propensity
from utils.dataset import RankingDataset, GenerationDataset, ranking_collate_fn, generation_collate_fn, combined_collate_fn
from utils.train_utils import load_data, NEFTune, parse_args

logger = get_logger(__name__)

max_psg_num = 20
START_IDX = ord('A')
ips_ij= [
    [3.80223161, 6.73697669, 9.2880819, 12.36685128, 15.08860662, 18.50508406, 22.01484911, 26.35992428, 29.67905463, 34.34664553, 39.96986238, 45.93732328, 52.79837508, 62.33046258, 72.34398627, 86.75161999, 101.39539722, 129.19146821, 179.16875359, 307.96011452],
    [9.85352897, 6.54648314, 8.62051319, 11.54946068, 13.69437429, 15.92676723, 17.3885676, 19.82534414, 21.46591167, 24.44306735, 27.30755285, 31.96177541, 35.20414362, 40.31954017, 46.24580633, 53.04578088, 59.67180832, 71.31981518, 86.45107716, 125.3177525],
    [15.98615686, 12.90271416, 9.15229493, 9.42542957, 11.29750094, 13.46408477, 15.41403637, 17.637432, 19.15284557, 21.57486912, 24.26364196, 27.1118788, 30.20962816, 33.94382769, 38.2718127, 42.97120238, 46.2169579, 51.77165551, 59.03685457, 72.9374722],
    [19.60147002, 15.52433925, 12.15062824, 10.7003851, 11.18526419, 13.29325959, 15.06403126, 16.75920994, 17.29127345, 19.09627068, 21.12349874, 23.26667961, 25.84937759, 28.68767154, 32.05501585, 35.64309418, 38.78050299, 43.36902342, 49.55769812, 63.31510692],
    [24.72873819, 19.55656734, 15.23460317, 12.9948673, 11.40625458, 12.51392405, 14.64764817, 16.43510064, 17.2796684, 18.6728508, 20.31356612, 21.47900099, 23.17841805, 24.70421641, 26.834962, 29.33614063, 31.03878241, 34.21362573, 38.70406045, 50.84477607],
    [29.53454283, 22.58821565, 19.4500769, 16.98512759, 15.77951023, 14.3188762, 14.35508387, 15.06475357, 16.19525121, 16.87100116, 17.12566128, 18.69186584, 19.65430492, 21.45846209, 23.23208471, 25.02281922, 27.32365444, 29.01556656, 32.22325572, 37.26729518],
    [33.00537709, 25.59815091, 21.62072559, 17.58236816, 16.21912182, 14.08292153, 13.40537327, 13.32895323, 15.18499868, 16.10313727, 16.85255844, 18.18494387, 19.94426963, 21.52412438, 23.09134755, 24.77386999, 27.99431486, 30.21313942, 34.16637207, 40.67925022],
    [31.01518112, 26.91590038, 25.17704414, 21.74357093, 20.22072824, 17.50583715, 15.78274477, 14.37762519, 14.97038644, 15.33032952, 15.68559791, 16.6298155, 17.81361997, 19.11255597, 20.02809658, 21.35218874, 23.86947183, 25.19947358, 28.18009328, 36.75859747],
    [29.84351372, 29.01336729, 25.75, 23.86089098, 20.7729416, 19.00133791, 17.18867643, 17.00039901, 15.85685809, 15.98045019, 16.48648606, 17.0160242, 17.35082199, 17.9380187, 18.51782546, 19.4568299, 20.07857023, 21.68946521, 24.08632319, 31.01544644],
    [28.49258327, 28.17665503, 29.77774896, 27.011527, 25.3854298, 20.7349064, 19.17397597, 16.64324789, 17.4641644, 16.47301275, 16.73443269, 16.95286346, 18.34482861, 18.37712507, 18.95892932, 18.52537197, 19.56851965, 18.93391923, 18.99272814, 19.99239698],
    [28.18178263, 29.14579023, 32.44578578, 30.32930756, 29.8088381, 25.52843727, 24.1967112, 21.1197233, 21.8473735, 19.70995071, 18.51978438, 17.43264666, 17.26491579, 16.47009083, 16.01083441, 15.28033116, 15.53674495, 15.15004864, 15.57939269, 17.83989615],
    [27.29815494, 26.65293476, 27.78069006, 28.02689409, 25.78671604, 24.66518939, 22.64026595, 21.45807566, 18.82578306, 17.7181882, 16.48829023, 15.83326111, 15.3522011, 15.52511598, 16.0880264, 16.87479963, 17.5689345, 18.83663096, 20.2772391, 24.73867429],
    [29.01521694, 29.14981407, 28.88427576, 28.4916477, 26.45515984, 25.34389798, 23.93940002, 22.80906125, 20.77848135, 19.41631379, 18.57936665, 17.18990608, 16.00700256, 15.38434319, 14.97583968, 15.13560611, 15.20566841, 16.16285621, 17.9375697, 23.08864394],
    [31.88070503, 31.59817877, 32.06900931, 30.98160433, 28.31044039, 26.56902703, 24.28452907, 23.25006176, 21.06295229, 20.09438247, 18.87701117, 17.79790136, 16.47923399, 15.46580779, 14.68971927, 14.29293919, 14.00659823, 14.43940394, 15.93062217, 23.16387463],
    [29.89202855, 27.23544897, 26.95867316, 25.78789112, 24.50074597, 23.58799389, 21.94677669, 21.28427224, 20.05932269, 19.41524305, 18.09308928, 17.61229203, 16.51701842, 16.48412281, 16.12645936, 16.05688079, 16.36125417, 17.0729613, 17.964387, 22.75848188],
    [31.81101227, 34.35640262, 35.29195413, 35.69436582, 34.30528723, 33.0121589, 31.67145024, 29.97652127, 27.29814021, 24.84772451, 23.05260016, 20.55728914, 18.46770868, 16.53018752, 14.92728977, 13.43388581, 12.08610411, 11.76761387, 11.61228977, 12.51220954],
    [35.16361847, 35.83667899, 40.93131012, 40.11680986, 41.30661468, 36.27716904, 34.3030391, 29.6645393, 30.27309364, 26.8255684, 25.11145076, 22.79522488, 21.98927871, 19.61807037, 17.85295246, 15.38169548, 13.13586127, 10.65369105, 8.78012717, 8.04510664],
    [31.49724291, 31.20265068, 30.56377475, 29.36420631, 27.65628043, 26.55168954, 25.65742061, 24.61852317, 22.68743221, 21.43637484, 20.49536262, 18.80273666, 17.53112755, 16.60201417, 15.80933876, 15.55796938, 15.13427094, 13.820424, 13.38333614, 15.30099587],
    [48.488633, 40.52385273, 36.40525152, 35.64193903, 32.76557619, 30.84482488, 27.61498969, 26.12377585, 22.50730359, 21.01093449, 19.27849467, 18.03081779, 16.60745515, 15.90524703, 15.23406499, 15.10486615, 14.5979071, 14.75228219, 11.82274846, 11.54970769],
    [33.75858622, 31.22751605, 31.68921976, 33.25511265, 32.2432659, 31.26220723, 29.62691674, 28.63620774, 25.83095072, 24.80002285, 23.56731985, 21.87054201, 20.30124377, 18.89626143, 17.47882448, 16.16313007, 14.79874373, 13.81425052, 13.07494214, 7.13486725]
]

ips_i = [6.16252161, 11.39984193, 16.27445162, 18.38305036, 21.03544197, 23.60947914, 23.7687037, 22.62122651, 22.05370579, 24.70317458, 24.64926912, 23.37665972, 24.66311809, 27.29298597, 24.91979738, 27.86071498, 31.36656674, 27.53052063, 29.46217846, 29.88083824]

def get_label_propensity_position(true_rank):
    init_rank  = [i for i in range(len(true_rank))]
    bij_postion = [(i,j) for i,j in zip(init_rank, true_rank)]
    return bij_postion

def main():
    args = parse_args()

    # Initialize the accelerator. We will let the accelerator handle device placement
    accelerator_log_kwargs = {}

    if args.with_tracking:
        accelerator_log_kwargs["log_with"] = args.report_to
        accelerator_log_kwargs["project_dir"] = args.output_dir

    accelerator = Accelerator(cpu=False, kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)], mixed_precision="bf16", gradient_accumulation_steps=args.gradient_accumulation_steps, **accelerator_log_kwargs)

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
    
    accelerator.wait_for_everyone()
    
    if args.config_name:
        config = AutoConfig.from_pretrained(
            args.config_name, cache_dir=args.cache_dir,
            trust_remote_code=args.trust_remote_code,
        )
    elif args.model_name_or_path:
        config = AutoConfig.from_pretrained(
            args.model_name_or_path, cache_dir=args.cache_dir,
            trust_remote_code=args.trust_remote_code,
        )
    else:
        config = CONFIG_MAPPING[args.model_type]()
        logger.warning("You are instantiating a new config instance from scratch.")

    if args.tokenizer_name:
        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer_name, use_fast=True, cache_dir=args.cache_dir, trust_remote_code=args.trust_remote_code
        )
    elif args.model_name_or_path:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name_or_path, use_fast=True, cache_dir=args.cache_dir, trust_remote_code=args.trust_remote_code
        )
    else:
        raise ValueError(
            "You are instantiating a new tokenizer from scratch. This is not supported by this script. "
            "You can do it from another script, save it, and load it from here, using --tokenizer_name."
        )
    
    if args.model_name_or_path:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            from_tf=bool(".ckpt" in args.model_name_or_path),
            cache_dir=args.cache_dir,
            config=config,
            attn_implementation="flash_attention_2",
            torch_dtype=torch.torch.bfloat16,
            low_cpu_mem_usage=args.low_cpu_mem_usage,
            trust_remote_code=args.trust_remote_code,
        )
    else:
        logger.info("Training new model from scratch")
        model = AutoModelForCausalLM.from_config(config, cache_dir=args.cache_dir, attn_implementation="flash_attention_2", trust_remote_code=args.trust_remote_code)

    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '<|end_of_text|>'})

    # We resize the embeddings only when necessary to avoid index errors.
    embedding_size = model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > embedding_size:
        model.resize_token_embeddings(len(tokenizer))


    decay_parameters = get_parameter_names(model, [nn.LayerNorm])
    decay_parameters = [name for name in decay_parameters if "bias" not in name]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if n in decay_parameters],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if n not in decay_parameters],
            "weight_decay": 0.0,
        },
    ]

    optimizer = bnb.optim.AdamW8bit(
        optimizer_grouped_parameters,
        lr=args.learning_rate,
    )

    # TODO: Load dataset file. (Skip eval for now)
    if not os.path.isfile(args.train_dataset_path):
        # Using Hugging Face dataset
        ds = load_dataset(args.train_dataset_path)
        raw_train_data = ds['train']
    else:
        raw_train_data = load_data(args.train_dataset_path)

    if not os.path.isfile(args.eval_dataset_path):
        ds = load_dataset(args.eval_dataset_path)
        raw_eval_data = ds['test']
    else:
        raw_eval_data = load_data(args.eval_dataset_path)

    if args.objective == "generation":
        train_dataset = GenerationDataset(raw_train_data, tokenizer)
        train_collate_fn = generation_collate_fn
    elif args.objective == "combined":
        train_dataset = GenerationDataset(raw_train_data, tokenizer, combined=True)
        train_collate_fn = combined_collate_fn
    else:
        train_dataset = RankingDataset(raw_train_data, tokenizer, type="train")        
        train_collate_fn = ranking_collate_fn

    eval_dataset = RankingDataset(raw_eval_data, tokenizer, type="eval")

    train_dataloader = DataLoader(
        train_dataset, shuffle=True, collate_fn=partial(train_collate_fn, tokenizer=tokenizer), batch_size=args.per_device_train_batch_size)
    eval_dataloader = DataLoader(
        eval_dataset, shuffle=False, collate_fn=partial(ranking_collate_fn, tokenizer=tokenizer), batch_size=args.per_device_eval_batch_size)
    
    # Load MSMARCO for evaluation
    # out_dir = os.path.join(args.beir_data_path, "datasets")
    out_dir = os.path.join(args.beir_data_path)
    data_path = os.path.join(out_dir, "msmarco")
    qrels = []
    _, _, qrels = GenericDataLoader(data_folder=data_path).load(split="dev") # Commented out to test generation training

    # Log a few random samples from the training set:
    for index in random.sample(range(len(train_dataset)), 3):
        logger.info(f"Sample {index} of the training set: {train_dataset[index]}.")
    
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps
        if overrode_max_train_steps
        else args.max_train_steps * accelerator.num_processes,
    )

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    
    # Add noise to embedding if using NEFTune
    if args.noisy_embedding_alpha is not None:
        model = NEFTune(model, args.noisy_embedding_alpha)

    # Prepare everything with our `accelerator`.
    train_dataloader, model, optimizer, lr_scheduler = accelerator.prepare(
        train_dataloader, model, optimizer, lr_scheduler
    )

    device = accelerator.device

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # Figure out how many steps we should save the Accelerator states
    checkpointing_steps = args.checkpointing_steps
    if checkpointing_steps is not None and checkpointing_steps.isdigit():
        checkpointing_steps = int(checkpointing_steps)

    if args.with_tracking:
        experiment_config = vars(args)
        experiment_config["lr_scheduler_type"] = experiment_config["lr_scheduler_type"].value
        accelerator.init_trackers("train_ranking", experiment_config)

    if args.objective != "generation":
        if args.ranking_loss == "lambda":
            ranking_loss_fn = lambdarank
        elif args.ranking_loss == "listnet":
            ranking_loss_fn = listNet
        elif args.ranking_loss == "ranknet":
            ranking_loss_fn = rank_net
        elif args.ranking_loss == "ips_ranknet_loss":
            ranking_loss_fn = rank_net_with_propensity
        # elif args.ranking_loss == "pairwise_debiasing":
        #     ranking_loss_fn = pairwise_debiasing
        # elif args.ranking_loss == "listwise_softmax_ips":
        #     ranking_loss_fn = listwise_softmax_ips
        else: 
            raise Exception("Invalid ranking loss specified. Choose from [lambda, listnet, ranknet, ips_ranknet_loss, pairwise_debiasing, listwise_softmax_ips]")
    
    # Train!
    total_batch_size = args.per_device_train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.per_device_train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    # Only show the progress bar once on each machine.
    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)
    completed_steps = 0
    starting_epoch = 0

    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint is not None or args.resume_from_checkpoint != "":
            checkpoint_path = args.resume_from_checkpoint
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the most recent checkpoint
            dirs = [f.name for f in os.scandir(os.getcwd()) if f.is_dir()]
            dirs.sort(key=os.path.getctime)
            path = dirs[-1]  # Sorts folders by date modified, most recent checkpoint is the last
            checkpoint_path = path
            path = os.path.basename(checkpoint_path)

        accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")
        accelerator.load_state(checkpoint_path)
        # Extract `epoch_{i}` or `step_{i}`
        training_difference = os.path.splitext(path)[0]

        if "epoch" in training_difference:
            starting_epoch = int(training_difference.replace("epoch_", "")) + 1
            resume_step = None
            completed_steps = starting_epoch * num_update_steps_per_epoch
        else:
            # need to multiply `gradient_accumulation_steps` to reflect real steps
            resume_step = int(training_difference.replace("step_", "")) * args.gradient_accumulation_steps
            starting_epoch = resume_step // len(train_dataloader)
            completed_steps = resume_step // args.gradient_accumulation_steps
            resume_step -= starting_epoch * len(train_dataloader)
        
    # update the progress_bar if load from checkpoint
    progress_bar.update(completed_steps)
    model.train()

    for epoch in range(starting_epoch, args.num_train_epochs):
        if args.with_tracking:
            step_loss = 0
            if args.objective == "combined":
                step_rank_loss = 0
                step_generate_loss = 0
        if args.resume_from_checkpoint and epoch == starting_epoch and resume_step is not None:
            # skip the first `n` batches in the dataloader when resuming from a checkpoint
            active_dataloader = accelerator.skip_first_batches(train_dataloader, resume_step)
        else:
            active_dataloader = train_dataloader

        for step, batch in enumerate(active_dataloader):
            with accelerator.autocast():
                with accelerator.accumulate(model):
                    if args.objective == "generation" or args.objective == "combined":
                        if args.objective == "generation":
                            tokenized_input, label = batch
                        else:
                            tokenized_input, label, rank_labels, source_lens = batch
                        tokenized_input = tokenized_input.to(device)
                    
                        outputs = model(tokenized_input)
                        logits = outputs.logits
                        logits = logits[..., :-1, :].contiguous()

                        # shift target for causal langauge modeling
                        labels = label[..., 1:].contiguous()
                        log_probs = -nn.functional.log_softmax(logits, dim=-1)
                        if labels.dim() == log_probs.dim() - 1:
                            labels = labels.unsqueeze(-1)

                        epsilon = 0.0
                        ignore_index = -100
                        padding_mask = labels.eq(ignore_index)

                        # In case the ignore_index is -100, the gather will fail, so we replace labels by 0. The padding_mask
                        # will ignore them in any case.
                        labels = torch.clamp(labels, min=0)
                        nll_loss = log_probs.gather(dim=-1, index=labels)
                        smoothed_loss = log_probs.sum(dim=-1, keepdim=True, dtype=torch.float32)

                        nll_loss.masked_fill_(padding_mask, 0.0)
                        smoothed_loss.masked_fill_(padding_mask, 0.0)

                        # Take the mean over the label dimensions, then divide by the number of active elements (i.e. not-padded):
                        num_active_elements = padding_mask.numel() - padding_mask.long().sum()
                        nll_loss = nll_loss.sum() / num_active_elements
                        smoothed_loss = smoothed_loss.sum() / (num_active_elements * log_probs.shape[-1])
                        loss =  (1 - epsilon) * nll_loss + epsilon * smoothed_loss       
                        generate_loss = (1 - epsilon) * nll_loss + epsilon * smoothed_loss      

                        if args.objective == "combined":
                            rank_losses = torch.zeros(len(rank_labels))
                            for batch_index, true_rank in enumerate(rank_labels):
                                pred_logits = outputs.logits[batch_index]
                                rank_pred_index = source_lens[batch_index]
                                pred = pred_logits[rank_pred_index]
                                gather_indices = [tokenizer.convert_tokens_to_ids(chr(c)) for c in range(START_IDX, START_IDX+len(true_rank))]
                                scores = torch.gather(pred, 0, torch.tensor(gather_indices).to(device))
                                scores_sorted, _ = scores.sort(descending=True, dim=-1)
                                true_scores = torch.gather(scores_sorted, 0, torch.tensor(true_rank).to(device))

                                if args.ips_type == "double":
                                    bij_postion = get_label_propensity_position(true_rank)
                                    # print("bij_postion ", bij_postion)
                                    ips_weight = torch.tensor([ips_ij[i][j] for (i,j) in bij_postion]).to(device)
                                else:
                                    ips_weight = torch.tensor(ips_i).to(device)
                                
                                if args.ranking_loss == "ranknet":
                                    rank_losses[batch_index] = ranking_loss_fn(scores.unsqueeze(0), true_scores.unsqueeze(0), weighted=args.weighted) 
                                elif args.ranking_loss == "ips_ranknet_loss":
                                    rank_losses[batch_index] = ranking_loss_fn(scores.unsqueeze(0), true_scores.unsqueeze(0), propensity=ips_weight.unsqueeze(0), weighted=args.weighted)
                                # elif args.ranking_loss == "pairwise_debiasing":
                                #     rank_losses[batch_index] = ranking_loss_fn(scores.unsqueeze(0), true_scores.unsqueeze(0), ips_weight.unsqueeze(0))
                                # elif args.ranking_loss == "listwise_softmax_ips":
                                #     rank_losses[batch_index] = ranking_loss_fn(scores.unsqueeze(0), true_scores.unsqueeze(0), weights=ips_weight.unsqueeze(0))      
                                else:
                                    rank_losses[batch_index] = ranking_loss_fn(scores.unsqueeze(0), true_scores.unsqueeze(0))
                                

                            rank_loss = rank_losses.mean().to(device)
                            if not torch.isnan(rank_loss):
                                if args.ranking_loss == "listnet":
                                    loss += torch.mul(rank_loss, 0.1)
                                elif args.ranking_loss == "ranknet" and args.weighted:
                                    loss += torch.mul(rank_loss, 10.0)
                                elif args.ranking_loss == "ips_ranknet_loss":
                                    loss += torch.mul(rank_loss, 10)
                                else:
                                    loss += rank_loss                                    
                                
                    else:
                        tokenized_input, label = batch
                        tokenized_input = tokenized_input.to(device)

                        outputs = model(**tokenized_input)
                        pred = outputs.logits[:,-1]

                        losses = torch.zeros(len(label))
                        for batch_index, item in enumerate(label):
                            gather_indices = [tokenizer.convert_tokens_to_ids(chr(c)) for c in range(START_IDX, START_IDX+len(item))]
                            scores = torch.gather(pred[batch_index], 0, torch.tensor(gather_indices).to(device))
                            scores_sorted, _ = scores.sort(descending=True, dim=-1)
                            true_scores = torch.gather(scores_sorted, 0, torch.tensor(item).to(device))

                            if args.ips_type == "double":
                                bij_postion = get_label_propensity_position(item)
                                ips_weight = torch.tensor([ips_ij[i][j] for (i,j) in bij_postion]).to(device)
                            else:
                                ips_weight = torch.tensor(ips_i).to(device)

                            if args.ranking_loss == "ranknet":
                                losses[batch_index] = ranking_loss_fn(scores.unsqueeze(0), true_scores.unsqueeze(0), weighted=args.weighted)
                            elif args.ranking_loss == "ips_ranknet_loss":
                                losses[batch_index] = ranking_loss_fn(scores.unsqueeze(0), true_scores.unsqueeze(0), propensity=ips_weight.unsqueeze(0), weighted=args.weighted)
                            else:
                                losses[batch_index] = ranking_loss_fn(scores.unsqueeze(0), true_scores.unsqueeze(0))

                        loss = losses.mean().to(device)

                    # We keep track of the loss at each epoch
                    if args.with_tracking:
                        step_loss += loss.detach().float()
                        if args.objective == "combined":
                            step_rank_loss += rank_loss.detach().float()
                            step_generate_loss += generate_loss.detach().float()
                    accelerator.backward(loss)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                completed_steps += 1
                if args.with_tracking:
                    print(
                        {
                            # "perplexity": perplexity,
                            # "eval_loss": eval_loss,
                            "train_loss": step_loss,
                        }
                    )
                    accelerator.log(
                        {
                            # "perplexity": perplexity,
                            # "eval_loss": eval_loss,
                            "train_loss": step_loss,
                        },
                        step=completed_steps,
                    )
                    if args.objective == "combined":
                        print(
                        {
                            # "perplexity": perplexity,
                            "generate_loss": step_generate_loss,
                            "rank_loss": step_rank_loss,
                        }
                        )
                        accelerator.log(
                        {
                            # "perplexity": perplexity,
                            "generate_loss": step_generate_loss,
                            "rank_loss": step_rank_loss,
                        },
                        step=completed_steps,
                        )
                        step_rank_loss = 0
                        step_generate_loss = 0
                    step_loss = 0
                progress_bar.update(1)
                
                # Evaluation
                if completed_steps > 0 and completed_steps % args.eval_steps == 0:                 
                    model.eval()
                    eval_results = dict()

                    for batch in tqdm(eval_dataloader):
                        tokenized_input, label = batch
                        tokenized_input = tokenized_input.to(device)
                        
                        with torch.no_grad():
                            outputs = model(**tokenized_input)
                            pred = outputs.logits[:,-1]

                        for batch_index, item in enumerate(label):
                            qid = item[0]
                            docids = item[1:101]
                            doc_scores = item[101:]

                            eval_results[qid] = dict()

                            gather_indices = [tokenizer.convert_tokens_to_ids(chr(c)) for c in range(START_IDX, START_IDX+max_psg_num)]
                            scores = torch.gather(pred[batch_index], 0, torch.tensor(gather_indices).to(device))
                            sort_idx = list(scores.argsort(descending=True, dim=-1).detach().cpu().numpy()) + [i for i in range(20,100)]
                            sorted_docids = np.array(docids)[sort_idx]

                            for idx, docid in enumerate(sorted_docids):
                                eval_results[qid][docid] = doc_scores[idx]

                    current_level = logging.getLogger().getEffectiveLevel()
                    logging.getLogger().setLevel(logging.WARNING)
                    ndcg, _map, recall, precision = evaluate_results("msmarco", qrels, eval_results)
                    logging.getLogger().setLevel(current_level)
                    if args.with_tracking:
                        print(
                            {
                                "eval_ndcg": ndcg["NDCG@10"],
                            }                            
                        )
                        accelerator.log(
                            {
                                "eval_ndcg": ndcg["NDCG@10"],
                            },
                            step=completed_steps,
                        )
                    # Back to training
                    model.train()

            if isinstance(checkpointing_steps, int):
                if completed_steps % checkpointing_steps == 0:
                    output_dir = f"step_{completed_steps}"
                    if args.output_dir is not None:
                        output_dir = os.path.join(args.output_dir, output_dir)
                    # accelerator.save_state(output_dir)
                    accelerator.wait_for_everyone()
                    unwrapped_model = accelerator.unwrap_model(model)
                    unwrapped_model.save_pretrained(
                        output_dir, is_main_process=accelerator.is_main_process, save_function=accelerator.save, state_dict=accelerator.get_state_dict(model)
                    )  
                    if accelerator.is_main_process:
                        tokenizer.save_pretrained(output_dir)
            if completed_steps >= args.max_train_steps:
                break

        if args.checkpointing_steps == "epoch":
            output_dir = f"epoch_{epoch}"
            if args.output_dir is not None:
                output_dir = os.path.join(args.output_dir, output_dir)
            # accelerator.save_state(output_dir)
            accelerator.wait_for_everyone()
            unwrapped_model = accelerator.unwrap_model(model)
            unwrapped_model.save_pretrained(
                output_dir, is_main_process=accelerator.is_main_process, save_function=accelerator.save, state_dict=accelerator.get_state_dict(model)
            )  
            if accelerator.is_main_process:
                tokenizer.save_pretrained(output_dir)

    if args.with_tracking:
        accelerator.end_training()

    if args.output_dir is not None:
        accelerator.wait_for_everyone()
        unwrapped_model = accelerator.unwrap_model(model)
        unwrapped_model.save_pretrained(
            args.output_dir, is_main_process=accelerator.is_main_process, save_function=accelerator.save, state_dict=accelerator.get_state_dict(model)
        )
        if accelerator.is_main_process:
            tokenizer.save_pretrained(args.output_dir)

if __name__ == "__main__":
    main()