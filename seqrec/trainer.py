import os
import torch
import numpy as np
from tqdm import tqdm
from torch.optim import AdamW
from .base import AbstractModel
from transformers.optimization import get_scheduler
from collections import defaultdict, OrderedDict
from .utils import get_file_name, get_total_steps
from .evaluator import Evaluator


class BaseTrainer(object):
    def __init__(self, config: dict, model: AbstractModel):
        self.config = config
        self.model = model
        self.accelerator = config['accelerator']
        self.evaluator = Evaluator(config)
        self.saved_model_ckpt = os.path.join(
            self.config['ckpt_dir'],
            get_file_name(self.config, suffix='.pth')
        )
        os.makedirs(os.path.dirname(self.saved_model_ckpt), exist_ok=True)
        self.best_metric = 0
        self.best_epoch = 0
        self.count = 0

        self.checkpoints_deque = []

    def train(self, train_dataloader, val_dataloader):
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config['lr'],
            weight_decay=self.config['weight_decay'],
        )
        total_n_steps = get_total_steps(self.config, train_dataloader)
        # scheduler = get_scheduler(
        #     name="cosine",
        #     optimizer=optimizer,
        #     num_warmup_steps=self.config['warmup_steps'],
        #     num_training_steps=total_n_steps,
        # )
        self.model, optimizer, train_dataloader, val_dataloader = self.accelerator.prepare(
            self.model, optimizer, train_dataloader, val_dataloader)
        self.config.pop('accelerator')
        self.accelerator.init_trackers(
            project_name="PreferDiff-Re",
            config=self.config
        )
        # Alternating training initialization: ensure the first step is an odd step (updates the encoder)
        # Note: freeze/unfreeze and _use_fixed_alpha must be applied to the unwrapped module
        # (setattr on the DDP wrapper does not propagate into the module, so forward reads would fail)
        alt_model = self.accelerator.unwrap_model(self.model)
        if hasattr(alt_model, 'use_alternating') and alt_model.use_alternating:
            if hasattr(alt_model, 'freeze_gate'):
                alt_model.freeze_gate()
            if hasattr(alt_model, 'unfreeze_encoder'):
                alt_model.unfreeze_encoder()
            if hasattr(alt_model, '_use_fixed_alpha'):
                alt_model._use_fixed_alpha = True
            if self.accelerator.is_main_process:
                print("INFO: Two-stage alternating training enabled: on odd steps the gate is frozen and the encoder is updated with alpha=0.5; on even steps the encoder is frozen and the gate is updated")
        
        n_epochs = np.ceil(total_n_steps / (len(train_dataloader) * self.accelerator.num_processes)).astype(int)
        best_epoch = 0
        best_val_score = -1
        for epoch in range(n_epochs):
            # Training
            self.model.train()
            total_loss = 0.0
            total_rec_loss = 0.0
            total_iso_loss_A = 0.0
            total_iso_loss_B = 0.0
            total_intent_loss = 0.0
            total_intent_ctr_loss = 0.0
            train_progress_bar = tqdm(
                train_dataloader,
                total=len(train_dataloader),
                desc=f"Training - [Epoch {epoch + 1}]",
            )
            global_step = epoch * len(train_dataloader)
            for batch_idx, batch in enumerate(train_progress_bar):
                step = global_step + batch_idx
                
                # ===== Two-stage alternating training =====
                # Odd steps: freeze the gate and update the encoder with alpha=0.5
                # Even steps: freeze the encoder and update the gate
                alt_model = self.accelerator.unwrap_model(self.model)
                if hasattr(alt_model, 'use_alternating') and alt_model.use_alternating:
                    if step % 2 == 0:  # odd step (step starts from 0, so 0 is the 1st step)
                        # Freeze the gate, unfreeze the encoder, force alpha=0.5
                        if hasattr(alt_model, 'freeze_gate'):
                            alt_model.freeze_gate()
                        if hasattr(alt_model, 'unfreeze_encoder'):
                            alt_model.unfreeze_encoder()
                        if hasattr(alt_model, '_use_fixed_alpha'):
                            alt_model._use_fixed_alpha = True
                    else:  # even step
                        # Freeze the encoder, unfreeze the gate, use the current gate
                        if hasattr(alt_model, 'freeze_encoder'):
                            alt_model.freeze_encoder()
                        if hasattr(alt_model, 'unfreeze_gate'):
                            alt_model.unfreeze_gate()
                        if hasattr(alt_model, '_use_fixed_alpha'):
                            alt_model._use_fixed_alpha = False
                
                optimizer.zero_grad()
                outputs = self.model(batch)
                loss = outputs['loss']
                self.accelerator.backward(loss)
                optimizer.step()
                # scheduler.step()
                total_loss = total_loss + loss.item()
                if 'rec_loss' in outputs:
                    total_rec_loss = total_rec_loss + outputs['rec_loss'].item()
                if 'iso_loss_A' in outputs:
                    total_iso_loss_A = total_iso_loss_A + outputs['iso_loss_A'].item()
                if 'iso_loss_B' in outputs:
                    total_iso_loss_B = total_iso_loss_B + outputs['iso_loss_B'].item()
                if 'intent_loss' in outputs:
                    total_intent_loss = total_intent_loss + outputs['intent_loss'].item()
                if 'intent_ctr_loss' in outputs:
                    total_intent_ctr_loss = total_intent_ctr_loss + outputs['intent_ctr_loss'].item()

            self.accelerator.log({"Loss/train_loss": total_loss / len(train_dataloader)}, step=epoch + 1)
            if total_rec_loss > 0 or total_iso_loss_A > 0 or total_iso_loss_B > 0 or total_intent_loss > 0:
                self.accelerator.log(
                    {
                        "Loss/train_rec_loss": total_rec_loss / len(train_dataloader),
                        "Loss/train_iso_loss_A": total_iso_loss_A / len(train_dataloader) if total_iso_loss_A > 0 else 0,
                        "Loss/train_iso_loss_B": total_iso_loss_B / len(train_dataloader) if total_iso_loss_B > 0 else 0,
                        "Loss/train_intent_loss": total_intent_loss / len(train_dataloader) if total_intent_loss > 0 else 0,
                        "Loss/train_intent_ctr_loss": total_intent_ctr_loss / len(train_dataloader) if total_intent_ctr_loss > 0 else 0,
                    },
                    step=epoch + 1,
                )
            # Print iso / intent loss monitoring to the terminal every epoch
            avg_iso_A = total_iso_loss_A / len(train_dataloader) if total_iso_loss_A > 0 else 0
            avg_iso_B = total_iso_loss_B / len(train_dataloader) if total_iso_loss_B > 0 else 0
            avg_rec = total_rec_loss / len(train_dataloader) if total_rec_loss > 0 else 0
            avg_intent = total_intent_loss / len(train_dataloader) if total_intent_loss > 0 else 0
            avg_intent_ctr = total_intent_ctr_loss / len(train_dataloader) if total_intent_ctr_loss > 0 else 0
            print(f'[Epoch {epoch+1:2d}] rec_loss={avg_rec:.4f}, iso_A(raw)={avg_iso_A:.2f}, iso_B(raw)={avg_iso_B:.2f}, '
                  f'iso_A(w)={avg_iso_A*self.config.get("lambda_iso",0):.4f}, iso_B(w)={avg_iso_B*self.config.get("lambda_iso_B",0):.4f}, '
                  f'intent_loss={avg_intent:.4f}, intent_ctr={avg_intent_ctr:.4f}')

            # Evaluation
            if (epoch + 1) % self.config['eval_interval'] == 0:
                all_results = self.evaluate(val_dataloader, split='val')
                if self.accelerator.is_main_process:
                    for key in all_results:
                        self.accelerator.log({f"Val_Metric/{key}": all_results[key]}, step=epoch + 1)
                    print(all_results)

                val_score = all_results[self.config['val_metric']]
                if val_score > best_val_score:
                    best_val_score = val_score
                    best_epoch = epoch + 1
                    if self.accelerator.is_main_process:
                        # Ensure all parameters are unfrozen before saving (avoid the alternating-training freeze states affecting the checkpoint)
                        alt_model = self.accelerator.unwrap_model(self.model)
                        if hasattr(alt_model, 'use_alternating') and alt_model.use_alternating:
                            if hasattr(alt_model, 'unfreeze_encoder'):
                                alt_model.unfreeze_encoder()
                            if hasattr(alt_model, 'unfreeze_gate'):
                                alt_model.unfreeze_gate()
                            if hasattr(alt_model, '_use_fixed_alpha'):
                                alt_model._use_fixed_alpha = False
                        if self.config['use_ddp']:  # unwrap model for saving
                            unwrapped_model = self.accelerator.unwrap_model(self.model)
                            torch.save(unwrapped_model.state_dict(), self.saved_model_ckpt)
                        else:
                            torch.save(self.model.state_dict(), self.saved_model_ckpt)
                        print(f'[Epoch {epoch + 1}] Saved model checkpoint to {self.saved_model_ckpt}')
                else:
                    print('Patience for {} Times'.format(epoch + 1 - best_epoch))

                if self.config['patience'] is not None and epoch + 1 - best_epoch >= self.config['patience']:
                    print(f'Early stopping at epoch {epoch + 1}')
                    break
        print(f'Best epoch: {best_epoch}, Best val score: {best_val_score}')

    def evaluate(self, dataloader, split='test'):

        self.model.eval()
        # Ensure all parameters are unfrozen before evaluation + turn off the fixed alpha=0.5 branch
        # (evaluate with the real gate; alternating-training freeze states must not affect inference)
        alt_model = self.accelerator.unwrap_model(self.model)
        if hasattr(alt_model, 'use_alternating') and alt_model.use_alternating:
            if hasattr(alt_model, 'unfreeze_encoder'):
                alt_model.unfreeze_encoder()
            if hasattr(alt_model, 'unfreeze_gate'):
                alt_model.unfreeze_gate()
            if hasattr(alt_model, '_use_fixed_alpha'):
                alt_model._use_fixed_alpha = False

        # oracle/divergence statistics are test-only: clear the cache before test to avoid val+test accumulation diluting them
        if split == 'test':
            unwrapped = self.accelerator.unwrap_model(self.model)
            if hasattr(unwrapped, 'reset_oracle_stats'):
                unwrapped.reset_oracle_stats()

        all_results = defaultdict(list)
        val_progress_bar = tqdm(
            dataloader,
            total=len(dataloader),
            desc=f"Eval - {split}",
        )
        for batch in val_progress_bar:
            with torch.no_grad():
                batch = {k: v.to(self.accelerator.device) if k != "seq_type" else v for k, v in batch.items()}
                if self.config['use_ddp']:  # ddp, gather data from all devices for evaluation
                    preds = self.model.module.predict(batch, n_return_sequences=self.evaluator.maxk)
                    all_preds, all_labels = self.accelerator.gather_for_metrics((preds, batch['labels']))
                    results = self.evaluator.calculate_metrics(all_preds, all_labels)
                else:
                    preds = self.model.predict(batch, n_return_sequences=self.evaluator.maxk)
                    results = self.evaluator.calculate_metrics(preds, batch['labels'])

                for key, value in results.items():
                    all_results[key].append(value)


        output_results = OrderedDict()
        for metric in self.config['metrics']:
            for k in self.config['topk']:
                key = f"{metric}@{k}"
                output_results[key] = torch.cat(all_results[key]).mean().item()
        return output_results

    def end(self):
        """
        Ends the training process and releases any used resources
        """
        self.accelerator.end_training()
