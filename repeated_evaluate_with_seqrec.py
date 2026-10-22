import argparse
import datetime
import numpy as np
from seqrec.runner import Runner
from seqrec.utils import parse_command_line_args
import os
import json
# import wandb
# # os.environ['CUDA_VISIBLE_DEVICES'] = '3'
# # os.environ['WANDB_API_KEY'] = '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'
# # 在导入任何可能使用wandb的模块之前设置
# os.environ['WANDB_DISABLED'] = 'true'
# os.environ['WANDB_MODE'] = 'disabled'
# os.environ['REPORT_TO'] = 'none'

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='SASRec_v2', help='Model name, options: SASRec, GRU4Rec, LateFusionSASRec')
    parser.add_argument('--dataset', type=str, default='Games_5core', help='Source domain')
    parser.add_argument('--exp_type', type=str, default='srec')

    parser.add_argument('--embedding', type=str, default='', help='Whether to use source domain data')
    parser.add_argument('--embedding2', type=str, default='', help='Second embedding path for dual-adapter fusion')
    parser.add_argument('--seq_embedding', type=str, default='', help='whether pre-trained sequence embeddings are used')
    parser.add_argument('--exp_seeds', type=str, default='2024,2025,2026', help='Comma-separated evaluation seeds')

    # parser.add_argument('--embedding', type=str, default='./item_info/Baby_AF2021/LLM2Vec_Mix6_SeqAug_Mistral-7B_step600_title_item_embs.npy', help='Whether to use source domain data')
    # parser.add_argument('--seq_embedding', type=str, default='./item_info/Baby_AF2021/LLM2Vec_Mix6_SeqAug_Mistral-7B_step600_{}_seq_embs.npy', help='whether pre-trained sequence embeddings are used')

    parser.add_argument('--lambda_geo', type=float, default=0.0)
    parser.add_argument('--lambda_geo_B', type=float, default=0.0)
    parser.add_argument('--geometry_reg_sample_size', type=int, default=0)
    parser.add_argument('--fixed_alpha', type=float, default=None,
                        help='固定融合权重 alpha（如 0.5）。设值则绕过门控强制平均，用于诊断两路是否互补')
    parser.add_argument('--logits_norm', type=str, default='',
                        help='融合前对两路 logits 做归一化以对齐尺度：softmax；空/None 则不归一化')
    parser.add_argument('--oracle_analysis', type=str, default='false',
                        help='评估时收集两路 top-k 与标签，打印动态路由理论上限（oracle）与两路分歧度')
    parser.add_argument('--save_final_embs', type=str, default='',
                        help='训练完成后导出最终 item embedding（adapter 输出）到该 .npy 路径，用于相似性统计')
    parser.add_argument('--save_embs_which', type=str, default='sum',
                        choices=['sum', 'A', 'B'],
                        help='--save_final_embs 导出哪一路：sum=两路适配器和的代理；'
                             'A=仅 CSFT 支路 adapter_A(emb_A)；B=仅 OpenAI 支路 adapter_B(emb_B)')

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
    args_dict = vars(args)  # 将 args 转换为字典

    # 合并字典，假设 command_line_configs 是一个字典
    merged_dict = {**args_dict, **command_line_configs}


    exp_seeds = [int(seed.strip()) for seed in args.exp_seeds.split(',') if seed.strip()]
    test_results = []
    # 日志标签用真实 embedding 文件名（避免多路实验时硬编码 "CSFT"/"OpenAI" 误导）
    emb_A_label = os.path.basename(args.embedding) if args.embedding else 'A'
    emb_B_label = os.path.basename(args.embedding2) if args.embedding2 else 'B'
    for seed in exp_seeds:
        merged_dict['rand_seed'] = seed

        runner = Runner(
            model_name=args.model,
            config_dict= merged_dict
        )
        test_result, exp_config = runner.run()

        # 打印最终门控权重 alpha 统计（LateFusionSASRec + fusion_gate 时）
        final_model = runner.accelerator.unwrap_model(runner.model)
        if hasattr(final_model, 'get_alpha_stats'):
            alpha_stats = final_model.get_alpha_stats()
            if alpha_stats is not None:
                # 样本级统计：mean, std, min, max, num_samples
                mean_a, std_a, min_a, max_a, n_samples = alpha_stats
                print(f"[ALPHA seed={seed}] final gate alpha (per-sample): mean={mean_a:.4f} ± std={std_a:.4f}, "
                      f"min={min_a:.4f}, max={max_a:.4f}, over {n_samples} samples "
                      f"(alpha>0.5 偏向支路 A/{emb_A_label})")
            else:
                print(f"[ALPHA seed={seed}] gate 未启用或无评估数据，跳过")

        # 打印早期融合的逐物品/逐位置 alpha 统计（fusion_stage='early' + early_fusion_mode='gate'）
        if hasattr(final_model, 'get_early_alpha_stats'):
            early_stats = final_model.get_early_alpha_stats()
            if early_stats is not None:
                mean_a, std_a, min_a, max_a, n_samples = early_stats
                print(f"[ALPHA-EARLY seed={seed}] item-level gate alpha (per-item/pos): mean={mean_a:.4f} ± std={std_a:.4f}, "
                      f"min={min_a:.4f}, max={max_a:.4f}, over {n_samples} items/positions "
                      f"(alpha>0.5 偏向支路 A/{emb_A_label})")

        # 打印两路 logits 尺度对比（归一化前原始尺度 + 归一化后尺度，验证量级对齐）
        if hasattr(final_model, 'get_logits_stats'):
            logits_stats = final_model.get_logits_stats()
            if logits_stats is not None:
                (mean_A, mean_B, std_A, std_B, ratio, n_batches,
                 nmA, nmB, nsA, nsB) = logits_stats
                print(f"[LOGITS seed={seed}] 归一化前 logits_A({emb_A_label}) mean={mean_A:.4f} std={std_A:.4f}, "
                      f"logits_B({emb_B_label}) mean={mean_B:.4f} std={std_B:.4f}, ratio(A/B)={ratio:.2f}; "
                      f"归一化后 mean_A={nmA:.4f} std_A={nsA:.4f}, mean_B={nmB:.4f} std_B={nsB:.4f}, "
                      f"logits_norm='{final_model.logits_norm}' over {n_batches} eval batches")

        # oracle/分歧度：动态路由理论上限 + 两路 top-k 重叠率（判断是否存在 per-user 互补空间）
        if hasattr(final_model, 'get_oracle_stats'):
            oracle_stats = final_model.get_oracle_stats()
            if oracle_stats is not None:
                k, jacc, div, recA, recB, recO, onlyA, onlyB, both, none, n_users = oracle_stats
                print(f"[ORACLE seed={seed}] top-{k} Jaccard={jacc:.4f} divergence={div:.4f} | "
                      f"recall: A({emb_A_label})={recA:.4f} B({emb_B_label})={recB:.4f} ORACLE={recO:.4f} | "
                      f"onlyA={onlyA*100:.1f}% onlyB={onlyB*100:.1f}% both={both*100:.1f}% none={none*100:.1f}% "
                      f"over {n_users} users")

        # 导出训练后的最终 item embedding（adapter 输出，hidden 维），用于相似性统计
        # 多 exp_seed 时每次覆盖，最终保留最后一个 seed 的模型导出
        if args.save_final_embs:
            final_model = runner.accelerator.unwrap_model(runner.model)
            # 仅 LateFusionSASRecBoost 支持 which
            # （SASRec / GRU4Rec 的 get_all_embeddings 不接受该参数）
            which_kwargs = ({'which': args.save_embs_which}
                            if args.model == 'LateFusionSASRecBoost' else {})
            final_embs = final_model.get_all_embeddings(**which_kwargs).detach().cpu().numpy()
            os.makedirs(os.path.dirname(args.save_final_embs), exist_ok=True)
            np.save(args.save_final_embs, final_embs)
            print(f"✅ 已导出最终 item embedding: {args.save_final_embs}, shape={final_embs.shape}")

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

