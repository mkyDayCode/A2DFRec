#!/bin/bash
DATASETS=("Video_Games" "Sports_and_Outdoors" "Arts_Crafts_and_Sewing")
SEQ_DATASETS=("Games_5core" "Sports_5core" "Arts_5core")
CSFT_BASES=(
    "./output/Qwen2-0.5B-CSFT-Video_Games-v1"
    "./output/Qwen2-0.5B-CSFT-Sports_and_Outdoors-v1"
    "./output/Qwen2-0.5B-CSFT-Arts_Crafts_and_Sewing-v1"
)

OPENAI_ID_MAP=""   # e.g. ./data/Video_Games/5-core/downstream/id_map.json

SEEDS=(42)                             # CSFT fine-tuning seed (iterate to extract CSFT embeddings)
FIXED_ALPHAS=(0.3)                     # Fixed alpha: skip the gate, final = 0.3*logits_A + logits_B (consistent for training and inference)
HIDDEN_SIZE=128
MODEL="LateFusionSASRecBoost"          # Clean gated variant (the fixed gating formula alpha*logits_A+logits_B is implemented only in this variant)
ADAPTER_DIMS="[512,-1]"
DO_CSFT_WHITENING=false                # true applies whitening to the CSFT embedding
DO_OPENAI_WHITENING=true               # true applies whitening to the OpenAI embedding
# -- Regularization ablation terms (enable/disable geo loss) --
LAMBDA_GEO=0                          # Branch A (CSFT) geometry regularization weight (0 disables it)
LAMBDA_GEO_B=0.01                  # Branch B (OpenAI) geometry regularization weight (0 disables it)
EXP_SEEDS="2027"                  # Diagnostic mode: single seed (restore "2027,2028" for formal experiments)
# -----------------------------------------
ORACLE_ANALYSIS=true                   # true prints oracle/divergence stats: per-branch recall, dynamic-routing upper bound, onlyA/onlyB/both ratios


echo "=== OpenAI + CSFT dual-path gated late-fusion pipeline (multi-dataset) ==="
echo "Start time: $(date)"
echo "Datasets to run: ${DATASETS[*]}"
echo "Corresponding SEQ datasets: ${SEQ_DATASETS[*]}"
echo "CSFT base: ${CSFT_BASES[*]}"
echo "SRS seeds: ${EXP_SEEDS}"

# Basic check: the three arrays must have the same length
if [ "${#DATASETS[@]}" -ne "${#SEQ_DATASETS[@]}" ] || [ "${#DATASETS[@]}" -ne "${#CSFT_BASES[@]}" ]; then
    echo "ERROR: DATASETS / SEQ_DATASETS / CSFT_BASES array lengths differ, exiting"
    exit 1
fi

# Environment setup: activate your own conda / virtualenv before running this script
export PYTHONDONTWRITEBYTECODE=1

echo "=== Environment info ==="
echo "Python path: $(which python3)"
echo "Conda env: $(conda info --envs | grep '*')"

NUM_DATASETS=${#DATASETS[@]}
for idx in $(seq 0 $((NUM_DATASETS - 1))); do
    DATASET="${DATASETS[$idx]}"
    SEQ_DATASET="${SEQ_DATASETS[$idx]}"
    CSFT_BASE="${CSFT_BASES[$idx]}"

    echo ""
    echo "############################################################"
    echo "# Processing dataset [$((idx + 1))/${NUM_DATASETS}]: ${DATASET} (seq=${SEQ_DATASET})"
    echo "############################################################"
    echo "CSFT base: ${CSFT_BASE}"

    DATA_PATH="./data/${DATASET}/5-core/downstream"
    OPENAI_PKL="./data/${DATASET}/5-core/info/openai_text_embedding_3_small.pkl"
    echo "OpenAI pkl: ${OPENAI_PKL}"

    # ===== Step 1: convert OpenAI pkl -> npy (one-time load, add padding row) =====
    echo ""
    echo "========== Step 1/2: convert OpenAI embedding (pkl -> npy) =========="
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

# 1. Load the pkl (may be a numpy array or a dict)
with open(pkl_path, 'rb') as f:
    obj = pickle.load(f)
print(f'[INFO] pkl type: {type(obj)}')
if isinstance(obj, dict):
    raw_keys = list(obj.keys())
    def _sort_key(k):
        try:
            return int(k)          # sort numeric keys by value so that '10' > '2'
        except (TypeError, ValueError):
            return None
    sk = [_sort_key(k) for k in raw_keys]
    order = sorted(range(len(raw_keys)), key=lambda i: (sk[i] is None, sk[i] if sk[i] is not None else str(raw_keys[i])))
    keys = [raw_keys[i] for i in order]
    arr = np.stack([np.asarray(obj[k], dtype=np.float32) for k in keys])
    print(f'[INFO] pkl is a dict, num keys={len(keys)}, sample keys={list(keys)[:5]}')
else:
    arr = np.asarray(obj, dtype=np.float32)
print(f'[INFO] pkl shape: {arr.shape}')

# 2. item_num (same alignment logic as run_qwen_csft_fusion_pipeline.sh)
with open(os.path.join(data_path, 'item_titles.json'), encoding='utf-8') as f:
    meta = json.load(f)
item_num = max(int(k) for k in meta)
print(f'[INFO] item_num (from item_titles.json): {item_num}')

# 3. Alignment: reorder by id_map first (when the pkl row index != item id), otherwise assume row order = item 1..N
id_map_path = os.environ.get('_ID_MAP', '') or ''
if id_map_path and os.path.exists(id_map_path):
    with open(id_map_path, encoding='utf-8') as f:
        mapping = json.load(f)
    dim = arr.shape[1]
    padded = np.zeros((item_num + 1, dim), dtype=np.float32)
    used = 0
    for k, v in mapping.items():
        old = int(k)              # 0-based original id
        row = int(v) - 1          # pkl row number (1-based) -> index
        if 0 <= old < item_num and 0 <= row < arr.shape[0]:
            padded[old + 1] = arr[row]   # padded[txt_id] = pkl row (row+1)
            used += 1
    print(f'[INFO] reordered by id_map: aligned {used}/{len(mapping)} items')
    if used < item_num:
        print(f'[WARN] aligned count {used} < item_num={item_num}, please check whether the mapping file is correct')
elif arr.shape[0] == item_num + 1:
    print('[INFO] pkl already contains a padding row, using it as is')
    padded = arr
elif arr.shape[0] == item_num:
    print('[INFO] pkl has no padding row, prepending zeros with row0=item1 -> [item_num+1, dim]')
    padded = np.zeros((item_num + 1, arr.shape[1]), dtype=np.float32)
    padded[1:] = arr
else:
    raise SystemExit(
        f'[FAIL] pkl row count {arr.shape[0]} does not match item_num={item_num}. '
        'Please make sure the pkl row order corresponds to item 1..N; if it is actually 0-based, adjust the offset manually')

os.makedirs(os.path.dirname(dst), exist_ok=True)
np.save(dst, padded)
print(f'[OK] conversion done: {arr.shape} -> {padded.shape} -> {dst}')
PY
    if [ $? -ne 0 ]; then
        echo "ERROR: OpenAI pkl conversion failed (${DATASET}), skipping this dataset"
        continue
    fi

    # 1b. OpenAI whitening (optional, global switch)
    if [ "$DO_OPENAI_WHITENING" = true ]; then
        echo ""
        echo "========== OpenAI whitening =========="
        OPENAI_WHITENED_EMB="./output/${DATASET}/openai_embs_whitened.npy"
        python tools/whiten_embeddings.py \
            --input "$OPENAI_NPY" \
            --output "$OPENAI_WHITENED_EMB"
        if [ $? -ne 0 ]; then
            echo "ERROR: OpenAI whitening failed (${DATASET}), skipping this dataset"
            continue
        fi
        echo "OK: OpenAI whitening done"
        OPENAI_FINAL_EMB="$OPENAI_WHITENED_EMB"
    else
        echo "SKIP: OpenAI whitening skipped"
        OPENAI_FINAL_EMB="$OPENAI_NPY"
    fi

    # ===== Step 2: iterate seeds for CSFT extraction + dual-path late-fusion training =====
    echo ""
    echo "========== Step 2/2: multi-seed CSFT extraction + dual-path late-fusion training =========="
    mkdir -p "./item_info/${SEQ_DATASET}"

    for SEED in "${SEEDS[@]}"; do
        echo ""
        echo "--- [${DATASET}] processing seed=${SEED} ---"

        CSFT_DIR="${CSFT_BASE}-seed${SEED}-full"
        SAVE_INFO="Qwen2-0.5B-CSFT-${DATASET}-v1-seed${SEED}"
        CSFT_EMB="./item_info/${SEQ_DATASET}/${SAVE_INFO}_title_item_embs.npy"

        # Extract CSFT embedding (always re-extract)
        echo "  Extracting CSFT embedding..."
        CUDA_VISIBLE_DEVICES=0 python extract_llm_embedding.py \
            --dataset="${SEQ_DATASET}" \
            --model_path="${CSFT_DIR}" \
            --item_prompt_type=title \
            --bidirectional=1 \
            --l2_norm \
            --save_info="${SAVE_INFO}"

        if [ $? -ne 0 ]; then
            echo "  ERROR: CSFT extraction failed (${DATASET}, seed=${SEED}), skipping"
            continue
        fi
        echo "  OK: CSFT extraction done"

        # CSFT whitening (optional, global switch)
        if [ "$DO_CSFT_WHITENING" = true ]; then
            echo "  Running CSFT whitening..."
            CSFT_WHITENED_EMB="./item_info/${SEQ_DATASET}/${SAVE_INFO}_title_item_embs_whitened.npy"
            python tools/whiten_embeddings.py \
                --input "$CSFT_EMB" \
                --output "$CSFT_WHITENED_EMB"
            if [ $? -ne 0 ]; then
                echo "  ERROR: CSFT whitening failed (${DATASET}, seed=${SEED}), skipping"
                continue
            fi
            echo "  OK: CSFT whitening done"
            CSFT_FINAL_EMB="$CSFT_WHITENED_EMB"
        else
            echo "  SKIP: CSFT whitening skipped"
            CSFT_FINAL_EMB="$CSFT_EMB"
        fi

        # Fixed-alpha sweep: if non-empty, iterate the list and bypass the gate with a fixed alpha fusion (alpha*A + B, alpha is the gain of branch A)
        if [ -n "$FIXED_ALPHAS" ]; then
            for FIXED_ALPHA in "${FIXED_ALPHAS[@]}"; do
                FIXED_ALPHA_ARGS=()
                if [ -n "$FIXED_ALPHA" ]; then
                    FIXED_ALPHA_ARGS=(--fixed_alpha="$FIXED_ALPHA")
                fi
                echo "  Dual-path late-fusion training (${DATASET}, CSFT seed=${SEED}, fixed_alpha=${FIXED_ALPHA}, SRS seeds=${EXP_SEEDS})..."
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
                    echo "  ERROR: training failed (${DATASET}, seed=${SEED}, fixed_alpha=${FIXED_ALPHA})"
                    continue
                fi
                echo "  OK: training done (${DATASET}, seed=${SEED}, fixed_alpha=${FIXED_ALPHA})"
            done
        else
            for FUSION_GATE_INIT in "${FUSION_GATE_INITS[@]}"; do
                echo "  Dual-path late-fusion training (${DATASET}, CSFT seed=${SEED}, fusion_gate_init=${FUSION_GATE_INIT}, SRS seeds=${EXP_SEEDS})..."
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
                    echo "  ERROR: training failed (${DATASET}, seed=${SEED}, fusion_gate_init=${FUSION_GATE_INIT})"
                    continue
                fi
                echo "  OK: training done (${DATASET}, seed=${SEED}, fusion_gate_init=${FUSION_GATE_INIT})"
            done
        fi
    done
done

echo ""
echo "DONE: all finished! Time: $(date)"
