#!/bin/bash
#SBATCH --job-name=OpenAICSFusion
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=A100
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=72:00:00
#SBATCH -o eval_logs/0917_alphaOnly_scan_%j.log

# =================================================
# OpenAI text-embedding-3-small + CSFT 双路门控后融合（多数据集版）
#
# 与 run_qwen_csft_fusion_pipeline.sh 的区别：支路 B 由 Qwen 原始输出
# 换成 OpenAI embedding（pkl，1536 维）。
#   - pkl 只能一次性读取（无法随时编码），故先转成 npy 再参与融合
#   - pkl 没有补 padding 行，转换时自动补 item 0 占位行（行数 = item_num+1）
#   - 支路 A（CSFT，896 维）与支路 B（OpenAI，1536 维）维度不同，
#     由 LateFusionSASRec 各自的 adapter 分别映射到 hidden_size
#   - 模型为 LateFusionSASRecBoost 的干净门控：alpha * logits_A + logits_B
#     （alpha = sigmoid(gate_proj(concat(user_A, user_B)))，B 路始终全量参与，alpha 只调制 A 路）
#   - pkl 由 tools/generate_openai_embeddings.py 生成：行号 = 0-based item_id
#     （全属性 item_str.json 编码，无 title 变体），OPENAI_ID_MAP 留空即可对齐
#
# 数据集列表与 run_openai_only_pipeline.sh 保持一致。
# DATASET / SEQ_DATASET / CSFT_BASE 通过并列数组一一对应。
# 超参扫描：固定门控融合系数 FIXED_ALPHAS 网格（见配置区），模型固定为 LateFusionSASRecBoost。
#
# 用法：
#   sbatch jobs/run_openai_csft_fusion_pipeline.sh
#   或直接 bash jobs/run_openai_csft_fusion_pipeline.sh
# =================================================

# ---------- 配置区（只需改这里）----------
# 注意：三个数组长度必须一致，按位置一一对应
DATASETS=("Video_Games" "Sports_and_Outdoors" "Arts_Crafts_and_Sewing")
SEQ_DATASETS=("Games_5core" "Sports_5core" "Arts_5core")
CSFT_BASES=(
    "./output/Qwen2-0.5B-CSFT-Video_Games-v1"
    "./output/Qwen2-0.5B-CSFT-Sports_and_Outdoors-v1"
    "./output/Qwen2-0.5B-CSFT-Arts_Crafts_and_Sewing-v1"
)
# DATASETS=("Video_Games" "Arts_Crafts_and_Sewing")
# SEQ_DATASETS=("Games_5core" "Arts_5core")
# CSFT_BASES=(
#     "./output/Qwen2-0.5B-Latent-SFT-Video_Games-v1"
#     "./output/Qwen2-0.5B-Latent-SFT-Arts_Crafts_and_Sewing-v1"
# )
# DATASETS=("Arts_Crafts_and_Sewing")
# SEQ_DATASETS=("Arts_5core")
# CSFT_BASES=(
#     "./output/Qwen2-0.5B-Latent-SFT-Arts_Crafts_and_Sewing-v1"
# )
# OpenAI embedding（pkl，一次性加载，1536 维）
# 由 tools/generate_openai_embeddings.py 生成：pkl 行号 = 0-based item_id，存于 info 目录
# pkl 行序对齐：若 pkl 是按一份重排映射编码的（pkl 行号 != item id），填该映射文件路径
# 本仓库生成的 pkl 已按 0-based item_id 编码，留空即可（走"顶部补零"分支自动对齐）
OPENAI_ID_MAP=""   # 如 ./data/Video_Games/5-core/downstream/id_map.json

SEEDS=(42)                             # CSFT 微调 seed（遍历提取 CSFT embedding）
FUSION_GATE_INITS=(0)
FIXED_ALPHAS=(0 0.1 0.3 0.5 0.7 1.0)   # 固定 alpha 扫描：非空则遍历该列表、绕过门控固定按 α 融合；空=正常训练门控
# FUSION_GATE_INITS=(0)
# sigmoid 后约为 0.05 / 0.1 / 0.2 / 0.5  / 0.7 / 0.8 / 0.9
HIDDEN_SIZE=128
MODEL="LateFusionSASRecBoost"          # 干净门控变体（固定门控公式 alpha*logits_A+logits_B 仅在该变体实现）
ADAPTER_DIMS="[512,-1]"
DO_CSFT_WHITENING=false                # true 则对 CSFT embedding 做白化
DO_OPENAI_WHITENING=false               # true 则对 OpenAI embedding 做白化
# —— 正则化消融项（开不开 geo loss）——
LAMBDA_GEO=0                          # 支路 A（CSFT）几何正则权重（0 则关闭）
LAMBDA_GEO_B=0                  # 支路 B（OpenAI）几何正则权重（0 则关闭）
EXP_SEEDS="2027,2028"             # SASRec 训练 seed
# -----------------------------------------
ORACLE_ANALYSIS=true                   # true 则打印 oracle/分歧度：两路单路 recall、动态路由理论上限、onlyA/onlyB/both 占比


echo "=== OpenAI + CSFT 双路门控后融合 pipeline（多数据集版）==="
echo "启动时间: $(date)"
echo "待跑数据集: ${DATASETS[*]}"
echo "对应 SEQ 数据集: ${SEQ_DATASETS[*]}"
echo "CSFT 基座: ${CSFT_BASES[*]}"
echo "SRS seeds: ${EXP_SEEDS}"

# 基本校验：三个数组长度必须一致
if [ "${#DATASETS[@]}" -ne "${#SEQ_DATASETS[@]}" ] || [ "${#DATASETS[@]}" -ne "${#CSFT_BASES[@]}" ]; then
    echo "❌ DATASETS / SEQ_DATASETS / CSFT_BASES 数组长度不一致，退出"
    exit 1
fi

# 环境初始化
source /public/home/yangzhe/miniconda3/etc/profile.d/conda.sh
conda activate llm2rec
export PYTHONDONTWRITEBYTECODE=1

echo "=== 环境信息 ==="
echo "Python路径: $(which python3)"
echo "Conda环境: $(conda info --envs | grep '*')"

NUM_DATASETS=${#DATASETS[@]}
for idx in $(seq 0 $((NUM_DATASETS - 1))); do
    DATASET="${DATASETS[$idx]}"
    SEQ_DATASET="${SEQ_DATASETS[$idx]}"
    CSFT_BASE="${CSFT_BASES[$idx]}"

    echo ""
    echo "############################################################"
    echo "# 处理数据集 [$((idx + 1))/${NUM_DATASETS}]: ${DATASET} (seq=${SEQ_DATASET})"
    echo "############################################################"
    echo "CSFT base: ${CSFT_BASE}"

    DATA_PATH="./data/${DATASET}/5-core/downstream"
    OPENAI_PKL="./data/${DATASET}/5-core/info/openai_text_embedding_3_small.pkl"
    echo "OpenAI pkl: ${OPENAI_PKL}"

    # ===== 步骤 1: 转换 OpenAI pkl -> npy（一次性加载，补 padding 行）=====
    echo ""
    echo "========== 步骤 1/2: 转换 OpenAI embedding (pkl -> npy) =========="
    OPENAI_NPY="./output/${DATASET}/openai_embs.npy"
    export _OPENAI_PKL="$OPENAI_PKL"
    export _OPENAI_NPY="$OPENAI_NPY"
    export _DATA_PATH="$DATA_PATH"
    export _ID_MAP="$OPENAI_ID_MAP"
    python - <<'PY'
import os, pickle, json
import numpy as np

pkl_path = os.environ['_OPENAI_PKL']
dst = os.environ['_OPENAI_NPY']
data_path = os.environ['_DATA_PATH']

# 1. 加载 pkl（可能是 numpy 数组或 dict）
with open(pkl_path, 'rb') as f:
    obj = pickle.load(f)
print(f'[INFO] pkl 类型: {type(obj)}')
if isinstance(obj, dict):
    raw_keys = list(obj.keys())
    def _sort_key(k):
        try:
            return int(k)          # 数字键按数值排序，避免 '10' < '2'
        except (TypeError, ValueError):
            return None
    sk = [_sort_key(k) for k in raw_keys]
    order = sorted(range(len(raw_keys)), key=lambda i: (sk[i] is None, sk[i] if sk[i] is not None else str(raw_keys[i])))
    keys = [raw_keys[i] for i in order]
    arr = np.stack([np.asarray(obj[k], dtype=np.float32) for k in keys])
    print(f'[INFO] pkl 为 dict，键数={len(keys)}，示例键={list(keys)[:5]}')
else:
    arr = np.asarray(obj, dtype=np.float32)
print(f'[INFO] pkl 形状: {arr.shape}')

# 2. item_num（与 run_qwen_csft_fusion_pipeline.sh 对齐逻辑一致）
with open(os.path.join(data_path, 'item_titles.json'), encoding='utf-8') as f:
    meta = json.load(f)
item_num = max(int(k) for k in meta)
print(f'[INFO] item_num(来自 item_titles.json): {item_num}')

# 3. 对齐：优先按 id_map 重排（pkl 行号 != item id 时），否则按 行序=item 1..N
id_map_path = os.environ.get('_ID_MAP', '') or ''
if id_map_path and os.path.exists(id_map_path):
    with open(id_map_path, encoding='utf-8') as f:
        mapping = json.load(f)
    dim = arr.shape[1]
    padded = np.zeros((item_num + 1, dim), dtype=np.float32)
    used = 0
    for k, v in mapping.items():
        old = int(k)              # 0-based 原 id
        row = int(v) - 1          # pkl 行号（1-based）-> 索引
        if 0 <= old < item_num and 0 <= row < arr.shape[0]:
            padded[old + 1] = arr[row]   # padded[txt_id] = pkl 第 row+1 行
            used += 1
    print(f'[INFO] 按 id_map 重排: 对齐 {used}/{len(mapping)} 个物品')
    if used < item_num:
        print(f'[WARN] 对齐数量 {used} < item_num={item_num}，请检查映射文件是否正确')
elif arr.shape[0] == item_num + 1:
    print('[INFO] pkl 已含 padding 行，直接使用')
    padded = arr
elif arr.shape[0] == item_num:
    print('[INFO] pkl 无 padding 行，按 行0=item1 顶部补零 -> [item_num+1, dim]')
    padded = np.zeros((item_num + 1, arr.shape[1]), dtype=np.float32)
    padded[1:] = arr
else:
    raise SystemExit(
        f'[FAIL] pkl 行数 {arr.shape[0]} 与 item_num={item_num} 不匹配。'
        '请确认 pkl 行序对应 item 1..N；若实际是 0-based 需要手动调整偏移')

os.makedirs(os.path.dirname(dst), exist_ok=True)
np.save(dst, padded)
print(f'[OK] 转换完成: {arr.shape} -> {padded.shape} -> {dst}')
PY
    if [ $? -ne 0 ]; then
        echo "❌ OpenAI pkl 转换失败 (${DATASET})，跳过该数据集"
        continue
    fi

    # 1b. OpenAI 白化（可选，全局开关）
    if [ "$DO_OPENAI_WHITENING" = true ]; then
        echo ""
        echo "========== OpenAI 白化处理 =========="
        OPENAI_WHITENED_EMB="./output/${DATASET}/openai_embs_whitened.npy"
        python tools/whiten_embeddings.py \
            --input "$OPENAI_NPY" \
            --output "$OPENAI_WHITENED_EMB"
        if [ $? -ne 0 ]; then
            echo "❌ OpenAI 白化失败 (${DATASET})，跳过该数据集"
            continue
        fi
        echo "✅ OpenAI 白化完成"
        OPENAI_FINAL_EMB="$OPENAI_WHITENED_EMB"
    else
        echo "⏭️  跳过 OpenAI 白化"
        OPENAI_FINAL_EMB="$OPENAI_NPY"
    fi

    # ===== 步骤 2: 遍历 seed 进行 CSFT 提取 + 双路后融合训练 =====
    echo ""
    echo "========== 步骤 2/2: 多 seed CSFT 提取 + 双路后融合训练 =========="
    mkdir -p "./item_info/${SEQ_DATASET}"

    for SEED in "${SEEDS[@]}"; do
        echo ""
        echo "--- [${DATASET}] 处理 seed=${SEED} ---"

        CSFT_DIR="${CSFT_BASE}-seed${SEED}-full"
        SAVE_INFO="Qwen2-0.5B-CSFT-${DATASET}-v1-seed${SEED}"
        CSFT_EMB="./item_info/${SEQ_DATASET}/${SAVE_INFO}_title_item_embs.npy"

        # 提取 CSFT embedding（每次强制重新提取）
        echo "  提取 CSFT embedding..."
        CUDA_VISIBLE_DEVICES=0 python extract_llm_embedding.py \
            --dataset="${SEQ_DATASET}" \
            --model_path="${CSFT_DIR}" \
            --item_prompt_type=title \
            --bidirectional=1 \
            --l2_norm \
            --save_info="${SAVE_INFO}"

        if [ $? -ne 0 ]; then
            echo "  ❌ CSFT 提取失败 (${DATASET}, seed=${SEED})，跳过"
            continue
        fi
        echo "  ✅ CSFT 提取完成"

        # CSFT 白化（可选，全局开关）
        if [ "$DO_CSFT_WHITENING" = true ]; then
            echo "  CSFT 白化处理..."
            CSFT_WHITENED_EMB="./item_info/${SEQ_DATASET}/${SAVE_INFO}_title_item_embs_whitened.npy"
            python tools/whiten_embeddings.py \
                --input "$CSFT_EMB" \
                --output "$CSFT_WHITENED_EMB"
            if [ $? -ne 0 ]; then
                echo "  ❌ CSFT 白化失败 (${DATASET}, seed=${SEED})，跳过"
                continue
            fi
            echo "  ✅ CSFT 白化完成"
            CSFT_FINAL_EMB="$CSFT_WHITENED_EMB"
        else
            echo "  ⏭️  跳过 CSFT 白化"
            CSFT_FINAL_EMB="$CSFT_EMB"
        fi

        # 固定 alpha 扫描：非空则遍历该列表、绕过门控固定按 α 融合（α·A + B，α 为 A 路增益系数）
        if [ -n "$FIXED_ALPHAS" ]; then
            for FIXED_ALPHA in "${FIXED_ALPHAS[@]}"; do
                FIXED_ALPHA_ARGS=()
                if [ -n "$FIXED_ALPHA" ]; then
                    FIXED_ALPHA_ARGS=(--fixed_alpha="$FIXED_ALPHA")
                fi
                echo "  双路后融合训练 (${DATASET}, CSFT seed=${SEED}, fixed_alpha=${FIXED_ALPHA}, SRS seeds=${EXP_SEEDS})..."
                CUDA_VISIBLE_DEVICES=0 python repeated_evaluate_with_seqrec.py \
                    --model=$MODEL \
                    --dataset=$SEQ_DATASET \
                    --embedding=$CSFT_FINAL_EMB \
                    --embedding2=$OPENAI_FINAL_EMB \
                    --adapter_dims="$ADAPTER_DIMS" \
                    --oracle_analysis="$ORACLE_ANALYSIS" \
                    "${FIXED_ALPHA_ARGS[@]}" \
                    --lambda_geo=$LAMBDA_GEO \
                    --lambda_geo_B=$LAMBDA_GEO_B \
                    --geometry_reg_sample_size=512 \
                    --hidden_size=$HIDDEN_SIZE \
                    --exp_seeds="$EXP_SEEDS"

                if [ $? -ne 0 ]; then
                    echo "  ❌ 训练失败 (${DATASET}, seed=${SEED}, fixed_alpha=${FIXED_ALPHA})"
                    continue
                fi
                echo "  ✅ 训练完成 (${DATASET}, seed=${SEED}, fixed_alpha=${FIXED_ALPHA})"
            done
        else
            for FUSION_GATE_INIT in "${FUSION_GATE_INITS[@]}"; do
                echo "  双路后融合训练 (${DATASET}, CSFT seed=${SEED}, fusion_gate_init=${FUSION_GATE_INIT}, SRS seeds=${EXP_SEEDS})..."
                CUDA_VISIBLE_DEVICES=0 python repeated_evaluate_with_seqrec.py \
                    --model=$MODEL \
                    --dataset=$SEQ_DATASET \
                    --embedding=$CSFT_FINAL_EMB \
                    --embedding2=$OPENAI_FINAL_EMB \
                    --adapter_dims="$ADAPTER_DIMS" \
                    --fusion_gate=true \
                    --fusion_gate_init=$FUSION_GATE_INIT \
                    --oracle_analysis="$ORACLE_ANALYSIS" \
                    --lambda_geo=$LAMBDA_GEO \
                    --lambda_geo_B=$LAMBDA_GEO_B \
                    --geometry_reg_sample_size=512 \
                    --hidden_size=$HIDDEN_SIZE \
                    --exp_seeds="$EXP_SEEDS"

                if [ $? -ne 0 ]; then
                    echo "  ❌ 训练失败 (${DATASET}, seed=${SEED}, fusion_gate_init=${FUSION_GATE_INIT})"
                    continue
                fi
                echo "  ✅ 训练完成 (${DATASET}, seed=${SEED}, fusion_gate_init=${FUSION_GATE_INIT})"
            done
        fi
    done
done

echo ""
echo "🎉 全部完成! 时间: $(date)"
