import torch
import numpy as np
from typing import Union

from accelerate import Accelerator
from torch.utils.data import DataLoader, Sampler
# import wandb

from .recdata import NormalRecData
from .base import AbstractModel

from .utils import get_config, init_device, init_seed, get_model, get_file_name, diagonalize_and_scale
from .trainer import BaseTrainer


class Runner:
    def __init__(
            self,
            model_name: Union[str, AbstractModel],
            config_dict: dict = None,
            config_file: str = None,
    ):
        self.config = get_config(
            model_name=model_name,
            config_file=config_file,
            config_dict=config_dict
        )
        print(self.config)

        # Automatically set devices and ddp
        self.config['device'], self.config['use_ddp'] = init_device()

#         wandb.init(
#             project="LLM2Rec_Eval",  # Replace with your project name
#             name=get_file_name(self.config),              # Set the desired run name
#         )
        self.accelerator = Accelerator()

        self.config['accelerator'] = self.accelerator

        init_seed(self.config['rand_seed'], self.config['reproducibility'])
        _ = NormalRecData(self.config).load_data()

        self.recdata = {
            'train': _[0],
            'valid': _[1],
            'test': _[2]
        }
        self.config['select_pool'] = _[3]
        self.config['item_num'] = _[4]
        self.config['eos_token'] = _[4] + 1

        if self.config['embedding']:
            # 双路独立投影融合：CSFT + RoBERTa 各过各的 adapter
            if self.config.get('embedding2'):
                emb1 = torch.tensor(np.load(self.config['embedding']), dtype=torch.float32).to(self.config['device'])
                emb2 = torch.tensor(np.load(self.config['embedding2']), dtype=torch.float32).to(self.config['device'])
                # 确保两路都有 padding 行（索引 0）
                target_len = self.config['item_num'] + 1
                if emb1.shape[0] != target_len:
                    emb1 = torch.cat([torch.zeros(1, emb1.shape[1], device=emb1.device), emb1], dim=0)
                if emb2.shape[0] != target_len:
                    emb2 = torch.cat([torch.zeros(1, emb2.shape[1], device=emb2.device), emb2], dim=0)
                pretrained_item_embeddings = [emb1, emb2]
            else:
                pretrained_item_embeddings = torch.tensor(np.load(self.config['embedding']), dtype=torch.float32).to(self.config['device'])

            # judge if "seq_embedding" in config.keys()
            if "seq_embedding" in self.config.keys() and self.config['seq_embedding']:
                base_seq_embedding_path = self.config['seq_embedding']
                train_seq_embedding_path = base_seq_embedding_path.format("train")
                valid_seq_embedding_path = base_seq_embedding_path.format("val")
                test_seq_embedding_path = base_seq_embedding_path.format("test")
                train_seq_embedding = torch.tensor(np.load(train_seq_embedding_path), dtype=torch.float32).to(self.config['device'])
                valid_seq_embedding = torch.tensor(np.load(valid_seq_embedding_path), dtype=torch.float32).to(self.config['device'])
                test_seq_embedding = torch.tensor(np.load(test_seq_embedding_path), dtype=torch.float32).to(self.config['device'])
                pretrained_item_embeddings = [pretrained_item_embeddings, train_seq_embedding, valid_seq_embedding, test_seq_embedding]

        else:
            pretrained_item_embeddings = None

        with self.accelerator.main_process_first():
            self.model = get_model(model_name)(self.config, pretrained_item_embeddings)

        print(self.model)
        # print(self.model.n_parameters)
        self.trainer = BaseTrainer(self.config, self.model)

    def run(self):
        train_dataloader = DataLoader(
                self.recdata['train'],
                batch_size=self.config['train_batch_size'],
                shuffle=True,
            )
        val_dataloader = DataLoader(
            self.recdata['valid'],
            batch_size=self.config['eval_batch_size'],
            shuffle=False,
        )
        test_dataloader = DataLoader(
            self.recdata['test'],
            batch_size=self.config['eval_batch_size'],
            shuffle=False,
        )

        # skip training for ItemKNN model
        if self.config['model'] != 'ItemKNN':
            # ===== 门控训练前诊断：冻结编码器 + 随机 adapter 的两路输出范数 =====
            # 仅在双路融合模型（LateFusionSASRec）上执行，单路模型跳过
            if hasattr(self.model, 'get_representation_A') and hasattr(self.model, 'get_representation_B'):
                if self.accelerator.is_main_process:
                    print("\n" + "="*60)
                    print("🔍 门控训练前诊断：冻结编码器 + 随机 adapter 的两路输出范数")
                    print("="*60)

                # 获取一个 batch（不放回，仅用于诊断）
                diagnostic_batch = next(iter(train_dataloader))
                # 将 batch 中的 tensor 移动到设备
                for k, v in diagnostic_batch.items():
                    if isinstance(v, torch.Tensor):
                        diagnostic_batch[k] = v.to(self.config['device'])

                # 诊断前先把模型移到设备（train() 内部才会做 accelerator.prepare()）
                self.model = self.model.to(self.config['device'])
                self.model.eval()
                with torch.no_grad():
                    item_seqs = diagnostic_batch['item_seqs']
                    all_item_ids = torch.arange(self.config['item_num'] + 1, device=item_seqs.device)

                    # 直接比较 adapter 输出（encoder 之前），
                    # 因为 shared_encoder 的 LayerNorm 会强制归一化输出范数到 sqrt(hidden_size)，
                    # 比较 encoder 输出没有区分度。
                    # adapter 输出 = items_emb，直接参与 logits 计算：logits = user_repr @ items_emb.T
                    items_emb_A = self.model.adapter_A(self.model.emb_A(all_item_ids))  # [N, H]
                    items_emb_B = self.model.adapter_B(self.model.emb_B(all_item_ids))  # [N, H]

                    # 序列维度 adapter 输出（排除 padding，更贴近实际训练分布）
                    seq_emb_A = self.model.adapter_A(self.model.emb_A(item_seqs))  # [B, T, H]
                    seq_emb_B = self.model.adapter_B(self.model.emb_B(item_seqs))  # [B, T, H]
                    mask = torch.ne(item_seqs, 0).float()  # [B, T]
                    seq_norm_A = (seq_emb_A.norm(p=2, dim=-1) * mask).sum() / mask.sum()
                    seq_norm_B = (seq_emb_B.norm(p=2, dim=-1) * mask).sum() / mask.sum()

                    norm_A = items_emb_A.norm(p=2, dim=-1).mean().item()
                    norm_B = items_emb_B.norm(p=2, dim=-1).mean().item()
                    ratio = norm_A / norm_B if norm_B > 0 else float('inf')
                    seq_ratio = seq_norm_A.item() / seq_norm_B.item() if seq_norm_B.item() > 0 else float('inf')

                    if self.accelerator.is_main_process:
                        print(f"  [adapter 输出范数 - 全库物品]")
                        print(f"  ||items_emb_A||_mean = {norm_A:.4f}")
                        print(f"  ||items_emb_B||_mean = {norm_B:.4f}")
                        print(f"  ||items_emb_A|| / ||items_emb_B|| = {ratio:.4f}")
                        print()
                        print(f"  [adapter 输出范数 - 序列（排除 padding）]")
                        print(f"  ||adapter_A_out||_mean = {seq_norm_A.item():.4f}")
                        print(f"  ||adapter_B_out||_mean = {seq_norm_B.item():.4f}")
                        print(f"  ||adapter_A_out|| / ||adapter_B_out|| = {seq_ratio:.4f}")
                        print()

                        # 两路 adapter 输出的余弦相似度（方向一致性）
                        items_A_norm = items_emb_A / (items_emb_A.norm(p=2, dim=-1, keepdim=True) + 1e-8)
                        items_B_norm = items_emb_B / (items_emb_B.norm(p=2, dim=-1, keepdim=True) + 1e-8)
                        cos_sim = (items_A_norm * items_B_norm).sum(dim=-1).mean().item()
                        print(f"  cos_sim(adapter_A_out, adapter_B_out) = {cos_sim:.4f}")
                        print()

                        # 诊断建议（基于序列维度，更贴近实际训练分布）
                        if seq_ratio > 2.0 or seq_ratio < 0.5:
                            print(f"  ⚠️  两路 adapter 输出范数差异较大（ratio={seq_ratio:.2f}），门控可能偏向某一路")
                            print(f"     建议：检查 adapter 初始化、考虑 logits_norm 或 zscore 归一化")
                        else:
                            print(f"  ✅ 两路 adapter 输出范数基本对齐（ratio={seq_ratio:.2f}）")
                if self.accelerator.is_main_process:
                    print("="*60 + "\n")

            self.trainer.train(train_dataloader, val_dataloader)

            self.accelerator.wait_for_everyone()
            self.model = self.accelerator.unwrap_model(self.model)

            if self.config.get('steps', None) != 0:
                self.model.load_state_dict(torch.load(self.trainer.saved_model_ckpt))
            else:
                """
                SASRec: ckpt/PDSRec-main.py_--model=SASRec_--sd=B_--td=B_--loss_type=ce_--lr=1e-2_--exp_type=lr-Sep-14-2024_09-29-11-ac20ba.pth
                DreamRec: ckpt/PDSRec-main.py_--model=DreamRec_--sd=B_--td=B_--hidden_size=3072_--exp_type=dim-Sep-13-2024_15-26-48-9c76db.pth
                Ours: ckpt/PDSRec-main.py_--model=PDSRec_--sd=B_--td=B_--loss_type=cosine_--ab=iids_--hidden_size=3072_--exp_type=ab-Sep-14-2024_15-53-12-06c9df.pth
                """
                ckpt_dict = {
                    'SASRec': 'ckpt/PDSRec-main.py_--model=SASRec_--sd=B_--td=B_--loss_type=ce_--lr=1e-2_--exp_type=lr-Sep-14-2024_09-29-11-ac20ba.pth',
                    'DreamRec': 'ckpt/PDSRec-main.py_--model=DreamRec_--sd=B_--td=B_--hidden_size=3072_--exp_type=dim-Sep-13-2024_15-26-48-9c76db.pth',
                    'PDSRec': 'ckpt/PDSRec-main.py_--model=PDSRec_--sd=B_--td=B_--loss_type=cosine_--ab=iids_--hidden_size=3072_--exp_type=ab-Sep-14-2024_15-53-12-06c9df.pth'
                }
                self.model.load_state_dict(torch.load(ckpt_dict[self.config['model']]))
                embeddings = self.model.get_current_embeddings()
                embeddings_np = embeddings.cpu().numpy()
                import numpy as np
                np.save('{}_{}_embeddings.npy'.format(self.config['model'], self.config['dataset']), embeddings_np)

            self.model, test_dataloader = self.accelerator.prepare(
                self.model, test_dataloader
            )
            if self.accelerator.is_main_process:
                print(f'Loaded best model checkpoint from {self.trainer.saved_model_ckpt}')

        if self.config.get('step', None) != 0:
            test_results = self.trainer.evaluate(test_dataloader)
            print(test_results)
            if self.accelerator.is_main_process:
                for key in test_results:
                    self.accelerator.log({f'Test_Metric/{key}': test_results[key]})

        if self.config['exp_type'] == 'check':
            np.save('{}_{}_vis_embeddings.npy'.format(self.config['model'], self.config['dataset']),
                    np.array(self.model.samples))
            np.save('{}_{}_pred_embeddings.npy'.format(self.config['model'], self.config['dataset']),
                    np.array(self.model.predict_embeddings.detach().cpu().numpy()))
            np.save('{}_{}_target_embeddings.npy'.format(self.config['model'], self.config['dataset']),
                    np.array(self.model.target_embedding.detach().cpu().numpy()))
        
        if self.accelerator.is_main_process:
            if self.config['save'] is False:
                import os
                if os.path.exists(self.trainer.saved_model_ckpt):
                    os.remove(self.trainer.saved_model_ckpt)
                    print(f"{self.trainer.saved_model_ckpt} has been deleted.")
                else:
                    print(f"{self.trainer.saved_model_ckpt} not found.")

        self.trainer.end()
        return test_results, self.config

