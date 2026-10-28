import argparse
import datetime
import numpy as np
from seqrec.runner import Runner
from seqrec.utils import parse_command_line_args
import os
import json

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='LateFusionSASRec', help='Model name, options: LateFusionSASRec')
    parser.add_argument('--dataset', type=str, default='Games_5core', help='Source domain')
    parser.add_argument('--exp_type', type=str, default='srec')

    parser.add_argument('--embedding', type=str, default='', help='Whether to use source domain data')
    parser.add_argument('--embedding2', type=str, default='', help='Second embedding path for dual-adapter fusion')
    parser.add_argument('--seq_embedding', type=str, default='', help='whether pre-trained sequence embeddings are used')
    parser.add_argument('--exp_seeds', type=str, default='2024,2025,2026,2027,2028', help='Comma-separated evaluation seeds')

    # parser.add_argument('--embedding', type=str, default='./item_info/Baby_AF2021/LLM2Vec_Mix6_SeqAug_Mistral-7B_step600_title_item_embs.npy', help='Whether to use source domain data')
    # parser.add_argument('--seq_embedding', type=str, default='./item_info/Baby_AF2021/LLM2Vec_Mix6_SeqAug_Mistral-7B_step600_{}_seq_embs.npy', help='whether pre-trained sequence embeddings are used')

    parser.add_argument('--lambda_iso', type=float, default=0.0,
                        help='Isotropy regularization weight for branch A (CSFT); 0 disables it')
    parser.add_argument('--lambda_iso_B', type=float, default=0.0,
                        help='Isotropy regularization weight for branch B (text-3-small); 0 disables it')
    parser.add_argument('--iso_reg_sample_size', type=int, default=0,
                        help='Max number of items sampled per batch when computing the iso regularization; 0 means no limit')
    parser.add_argument('--fixed_alpha', type=float, default=None,
                        help='Fixed fusion weight alpha (e.g. 0.5). If set, bypasses the gate and forces averaging, to diagnose whether the two branches are complementary')
    parser.add_argument('--oracle_analysis', type=str, default='false',
                        help='During evaluation, collect both branches top-k and labels, and print the theoretical upper bound of dynamic routing (oracle) plus the divergence between branches')
    parser.add_argument('--save_final_embs', type=str, default='',
                        help='After training, export the final item embeddings (adapter output) to this .npy path for similarity statistics')
    parser.add_argument('--save_embs_which', type=str, default='sum',
                        choices=['sum', 'A', 'B'],
                        help='Which branch --save_final_embs exports: '
                             'sum=proxy for the sum of both adapters; '
                             'A=only the CSFT branch adapter_A(emb_A); B=only the text-3-small branch adapter_B(emb_B)')

    return parser.parse_known_args()



def calculate_mean_and_std(results):
    metrics = {}
    for result in results:
        for key, value in result.items():
            if key not in metrics:
                metrics[key] = []
            metrics[key].append(value)
    
    stats = {}
    for metric, values in metrics.items():
        mean = np.mean(values)
        std = np.std(values)
        stats[metric] = (float(mean), float(std))
    
    return stats



if __name__ == '__main__':
    args, unparsed_args = parse_args()
    command_line_configs = parse_command_line_args(unparsed_args)
    args_dict = vars(args)  # Convert args to a dict

    # Merge the dicts, assuming command_line_configs is a dict
    merged_dict = {**args_dict, **command_line_configs}


    exp_seeds = [int(seed.strip()) for seed in args.exp_seeds.split(',') if seed.strip()]
    test_results = []
    # Use real embedding file names as log labels (avoids the misleading hard-coded "CSFT"/"text-3-small" in multi-branch experiments)
    emb_A_label = os.path.basename(args.embedding) if args.embedding else 'A'
    emb_B_label = os.path.basename(args.embedding2) if args.embedding2 else 'B'
    for seed in exp_seeds:
        merged_dict['rand_seed'] = seed

        runner = Runner(
            model_name=args.model,
            config_dict= merged_dict
        )
        test_result, exp_config = runner.run()

        # Print final gate weight alpha stats (for LateFusionSASRec + fusion_gate)
        final_model = runner.accelerator.unwrap_model(runner.model)
        if hasattr(final_model, 'get_alpha_stats'):
            alpha_stats = final_model.get_alpha_stats()
            if alpha_stats is not None:
                # Per-sample stats: mean, std, min, max, num_samples
                mean_a, std_a, min_a, max_a, n_samples = alpha_stats
                print(f"[ALPHA seed={seed}] final gate alpha (per-sample): mean={mean_a:.4f} ± std={std_a:.4f}, "
                      f"min={min_a:.4f}, max={max_a:.4f}, over {n_samples} samples "
                      f"(alpha>0.5 leans toward branch A/{emb_A_label})")
            else:
                print(f"[ALPHA seed={seed}] gate not enabled or no evaluation data, skipping")

        # Print per-item/per-position alpha stats for early fusion (fusion_stage='early' + early_fusion_mode='gate')
        if hasattr(final_model, 'get_early_alpha_stats'):
            early_stats = final_model.get_early_alpha_stats()
            if early_stats is not None:
                mean_a, std_a, min_a, max_a, n_samples = early_stats
                print(f"[ALPHA-EARLY seed={seed}] item-level gate alpha (per-item/pos): mean={mean_a:.4f} ± std={std_a:.4f}, "
                      f"min={min_a:.4f}, max={max_a:.4f}, over {n_samples} items/positions "
                      f"(alpha>0.5 leans toward branch A/{emb_A_label})")

        # Print the logits scale comparison between the two branches (raw scale, no normalization)
        if hasattr(final_model, 'get_logits_stats'):
            logits_stats = final_model.get_logits_stats()
            if logits_stats is not None:
                mean_A, mean_B, std_A, std_B, ratio, n_batches = logits_stats
                print(f"[LOGITS seed={seed}] logits_A({emb_A_label}) mean={mean_A:.4f} std={std_A:.4f}, "
                      f"logits_B({emb_B_label}) mean={mean_B:.4f} std={std_B:.4f}, ratio(A/B)={ratio:.2f} "
                      f"over {n_batches} eval batches")

        # Oracle/divergence: theoretical upper bound of dynamic routing + top-k overlap between branches (checks for per-user complementarity)
        if hasattr(final_model, 'get_oracle_stats'):
            oracle_stats = final_model.get_oracle_stats()
            if oracle_stats is not None:
                k, jacc, div, recA, recB, recO, onlyA, onlyB, both, none, n_users = oracle_stats
                print(f"[ORACLE seed={seed}] top-{k} Jaccard={jacc:.4f} divergence={div:.4f} | "
                      f"recall: A({emb_A_label})={recA:.4f} B({emb_B_label})={recB:.4f} ORACLE={recO:.4f} | "
                      f"onlyA={onlyA*100:.1f}% onlyB={onlyB*100:.1f}% both={both*100:.1f}% none={none*100:.1f}% "
                      f"over {n_users} users")

        # Export the final item embeddings after training (adapter output, hidden dim) for similarity statistics
        # With multiple exp_seeds this is overwritten each run; the export from the last seed is kept
        if args.save_final_embs:
            final_model = runner.accelerator.unwrap_model(runner.model)
            # Only LateFusionSASRec supports the which argument
            # (get_all_embeddings of SASRec / GRU4Rec does not accept it)
            which_kwargs = ({'which': args.save_embs_which}
                            if args.model == 'LateFusionSASRec' else {})
            final_embs = final_model.get_all_embeddings(**which_kwargs).detach().cpu().numpy()
            os.makedirs(os.path.dirname(args.save_final_embs), exist_ok=True)
            np.save(args.save_final_embs, final_embs)
            print(f"OK: exported final item embeddings -> {args.save_final_embs}, shape={final_embs.shape}")

        test_results.append(test_result)
    
    # calcuate average and std of test results
    stats = calculate_mean_and_std(test_results)

    result_save_dir = f"./Results/{exp_config['dataset']}/{exp_config['model']}/lr_{exp_config['lr']}_dr_{exp_config['dropout']}_time_{datetime.datetime.now().strftime('%b-%d-%Y_%H-%M-%S')}_emb_{exp_config['embedding']}"
    if not os.path.exists(result_save_dir):
        os.makedirs(result_save_dir)
    # write the stats to local txt file
    with open(f'{result_save_dir}/results.txt', 'a') as f:
        f.write(f"Final Results for {exp_config['model']} on {exp_config['dataset']}:\n")
        for key, value in stats.items():
            f.write(f'{key}: {value}\n')
        
        # write the results of each experiment
        f.write("\n\n")
        f.write("Results of each experiment:\n")
        for i, result in enumerate(test_results):
            f.write(f"Experiment {i+1}:\n")
            for key, value in result.items():
                f.write(f'{key}: {value}\n')
            f.write("\n")
    
    # save config as pretty json file
    with open(f'{result_save_dir}/config.json', 'w') as f:
        json.dump(merged_dict, f, indent=4)

    print("Finished:")
    print(stats)

# CUDA_VISIBLE_DEVICES=3 accelerate launch --main_process_port=12324 main.py --model=PDSRec --sd=T --td=T 

