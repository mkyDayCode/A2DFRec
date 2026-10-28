#!/bin/bash

# =================================================
# A2DFRec: dual-path decision-level late fusion (precomputed embedding version)
#
# Branch A: CSFT item embedding (pre-generated .npy)
# Branch B: text-embedding-3-small item embedding (pre-generated .npy)
# Model: LateFusionSASRec
#       final = alpha * logits_A + logits_B
#       alpha = sigmoid(gate_proj(concat(user_A, user_B))), branch B always participates at full weight
#
# This script contains no CSFT training / LLM embedding extraction logic; it only reads existing npy files:
#   - Both npy files must have item_num + 1 rows (row 0 is the padding placeholder)
#   - If the row count is not item_num + 1, Runner prepends one zero-vector row
#   - Sequence data lives in data/<DATASET>/5-core/downstream/
#       requires data.txt / train_data.txt / val_data.txt / test_data.txt
#
# Usage:
#   bash jobs/run_a2dfrec_pipeline.sh
#   (to save logs: bash jobs/run_a2dfrec_pipeline.sh > run.log 2>&1)
#
# To switch to other datasets: update the config section below accordingly
#   DATASETS / SEQ_DATASETS / CSFT_EMBS / TEXT_3_SMALL_EMBS (four index-aligned arrays)
# =================================================

# ---------- Config section (only edit here) ----------
# Note: the four arrays must have the same length and be aligned by position
DATASETS=("Video_Games")
SEQ_DATASETS=("Games_5core")
CSFT_EMBS=(
    "./item_info/Games_5core/Qwen2-0.5B-CSFT-Video_Games-v1-seed42_title_item_embs.npy"
)
TEXT_3_SMALL_EMBS=(
    "./output/Video_Games/text_3_small_embs.npy"
)

# Three-dataset config (uncomment to restore, and comment out the single-dataset config above)
# DATASETS=("Video_Games" "Sports_and_Outdoors" "Arts_Crafts_and_Sewing")
# SEQ_DATASETS=("Games_5core" "Sports_5core" "Arts_5core")
# CSFT_EMBS=(
#     "./item_info/Games_5core/Qwen2-0.5B-CSFT-Video_Games-v1-seed42_title_item_embs.npy"
#     "./item_info/Sports_5core/Qwen2-0.5B-CSFT-Sports_and_Outdoors-v1-seed42_title_item_embs.npy"
#     "./item_info/Arts_5core/Qwen2-0.5B-CSFT-Arts_Crafts_and_Sewing-v1-seed42_title_item_embs.npy"
# )
# TEXT_3_SMALL_EMBS=(
#     "./output/Video_Games/text_3_small_embs.npy"
#     "./output/Sports_and_Outdoors/text_3_small_embs.npy"
#     "./output/Arts_Crafts_and_Sewing/text_3_small_embs.npy"
# )

FUSION_GATE_INITS=(0)
FIXED_ALPHAS=(0.3)                     # Fixed alpha: skip the gate, final = 0.3*logits_A + logits_B
# FIXED_ALPHAS=()                      # Leave empty to use the dynamic gate
# FIXED_ALPHAS=(0 0.1 0.3 0.5 0.7 1.0)  # Fixed alpha sweep (note: 0 leaves branch A without gradients)
HIDDEN_SIZE=128
MODEL="LateFusionSASRec"
ADAPTER_DIMS="[512,-1]"
DO_CSFT_WHITENING=false                # true applies whitening to the CSFT embedding
DO_TEXT_3_SMALL_WHITENING=true         # true applies whitening to the text-embedding-3-small embedding
# -- Regularization ablation terms (enable/disable iso isotropy regularization) --
LAMBDA_ISO=0                           # Branch A (CSFT) isotropy regularization weight (0 disables it)
LAMBDA_ISO_B=0.01                      # Branch B (text-3-small) isotropy regularization weight (0 disables it)
EXP_SEEDS="2024,2025,2026,2027,2028"   # SRS training/evaluation seeds (5)
ORACLE_ANALYSIS=true                   # true prints oracle/divergence stats: single-path recall, dynamic routing upper bound
# -----------------------------------------

echo "=== A2DFRec dual-path gated late-fusion pipeline (precomputed embedding version) ==="
echo "Start time: $(date)"
echo "Datasets to run: ${DATASETS[*]}"
echo "Corresponding SEQ datasets: ${SEQ_DATASETS[*]}"
echo "SRS seeds: ${EXP_SEEDS}"

# Basic check: the four arrays must have the same length
if [ "${#DATASETS[@]}" -ne "${#SEQ_DATASETS[@]}" ] || \
   [ "${#DATASETS[@]}" -ne "${#CSFT_EMBS[@]}" ] || \
   [ "${#DATASETS[@]}" -ne "${#TEXT_3_SMALL_EMBS[@]}" ]; then
    echo "ERROR: DATASETS / SEQ_DATASETS / CSFT_EMBS / TEXT_3_SMALL_EMBS array lengths differ, exiting"
    exit 1
fi

# Environment requirement: activate a Python environment with torch / accelerate / transformers before running
export PYTHONDONTWRITEBYTECODE=1

NUM_DATASETS=${#DATASETS[@]}
for idx in $(seq 0 $((NUM_DATASETS - 1))); do
    DATASET="${DATASETS[$idx]}"
    SEQ_DATASET="${SEQ_DATASETS[$idx]}"
    CSFT_EMB="${CSFT_EMBS[$idx]}"
    TEXT_3_SMALL_EMB="${TEXT_3_SMALL_EMBS[$idx]}"

    echo ""
    echo "############################################################"
    echo "# Processing dataset [$((idx + 1))/${NUM_DATASETS}]: ${DATASET} (seq=${SEQ_DATASET})"
    echo "############################################################"
    echo "CSFT embedding: ${CSFT_EMB}"
    echo "text-3-small embedding: ${TEXT_3_SMALL_EMB}"

    DATA_PATH="./data/${DATASET}/5-core/downstream"

    # ===== Step 1: check input files =====
    MISSING=0
    for F in "$CSFT_EMB" "$TEXT_3_SMALL_EMB" \
             "${DATA_PATH}/data.txt" "${DATA_PATH}/train_data.txt" \
             "${DATA_PATH}/val_data.txt" "${DATA_PATH}/test_data.txt"; do
        if [ ! -f "$F" ]; then
            echo "ERROR: missing file: $F"
            MISSING=1
        fi
    done
    if [ $MISSING -ne 0 ]; then
        echo "SKIP: dataset ${DATASET} (prepare the files above first)"
        continue
    fi
    echo "OK: input file check passed"

    # ===== Step 2: optional whitening =====
    CSFT_FINAL_EMB="$CSFT_EMB"
    if [ "$DO_CSFT_WHITENING" = true ]; then
        echo ""
        echo "========== CSFT whitening =========="
        CSFT_WHITENED_EMB="${CSFT_EMB%.npy}_whitened.npy"
        python tools/whiten_embeddings.py \
            --input "$CSFT_EMB" \
            --output "$CSFT_WHITENED_EMB"
        if [ $? -ne 0 ]; then
            echo "ERROR: CSFT whitening failed (${DATASET}), skipping this dataset"
            continue
        fi
        echo "OK: CSFT whitening done"
        CSFT_FINAL_EMB="$CSFT_WHITENED_EMB"
    else
        echo "SKIP: CSFT whitening skipped"
    fi

    TEXT_3_SMALL_FINAL_EMB="$TEXT_3_SMALL_EMB"
    if [ "$DO_TEXT_3_SMALL_WHITENING" = true ]; then
        echo ""
        echo "========== text-3-small whitening =========="
        TEXT_3_SMALL_WHITENED_EMB="${TEXT_3_SMALL_EMB%.npy}_whitened.npy"
        python tools/whiten_embeddings.py \
            --input "$TEXT_3_SMALL_EMB" \
            --output "$TEXT_3_SMALL_WHITENED_EMB"
        if [ $? -ne 0 ]; then
            echo "ERROR: text-3-small whitening failed (${DATASET}), skipping this dataset"
            continue
        fi
        echo "OK: text-3-small whitening done"
        TEXT_3_SMALL_FINAL_EMB="$TEXT_3_SMALL_WHITENED_EMB"
    else
        echo "SKIP: text-3-small whitening skipped"
    fi

    # ===== Step 3: dual-path late-fusion training and evaluation =====
    echo ""
    echo "========== Dual-path late-fusion training =========="

    if [ -n "$FIXED_ALPHAS" ]; then
        for FIXED_ALPHA in "${FIXED_ALPHAS[@]}"; do
            FIXED_ALPHA_ARGS=()
            if [ -n "$FIXED_ALPHA" ]; then
                FIXED_ALPHA_ARGS=(--fixed_alpha="$FIXED_ALPHA")
            fi
            echo "  Training (${DATASET}, fixed_alpha=${FIXED_ALPHA}, SRS seeds=${EXP_SEEDS})..."
            CUDA_VISIBLE_DEVICES=0 python repeated_evaluate_with_seqrec.py \
                --model=$MODEL \
                --dataset=$SEQ_DATASET \
                --embedding=$CSFT_FINAL_EMB \
                --embedding2=$TEXT_3_SMALL_FINAL_EMB \
                --adapter_dims="$ADAPTER_DIMS" \
                --oracle_analysis="$ORACLE_ANALYSIS" \
                "${FIXED_ALPHA_ARGS[@]}" \
                --lambda_iso=$LAMBDA_ISO \
                --lambda_iso_B=$LAMBDA_ISO_B \
                --iso_reg_sample_size=512 \
                --hidden_size=$HIDDEN_SIZE \
                --exp_seeds="$EXP_SEEDS"

            if [ $? -ne 0 ]; then
                echo "  ERROR: training failed (${DATASET}, fixed_alpha=${FIXED_ALPHA})"
                continue
            fi
            echo "  OK: training done (${DATASET}, fixed_alpha=${FIXED_ALPHA})"
        done
    else
        for FUSION_GATE_INIT in "${FUSION_GATE_INITS[@]}"; do
            echo "  Training (${DATASET}, fusion_gate_init=${FUSION_GATE_INIT}, SRS seeds=${EXP_SEEDS})..."
            CUDA_VISIBLE_DEVICES=0 python repeated_evaluate_with_seqrec.py \
                --model=$MODEL \
                --dataset=$SEQ_DATASET \
                --embedding=$CSFT_FINAL_EMB \
                --embedding2=$TEXT_3_SMALL_FINAL_EMB \
                --adapter_dims="$ADAPTER_DIMS" \
                --fusion_gate=true \
                --fusion_gate_init=$FUSION_GATE_INIT \
                --oracle_analysis="$ORACLE_ANALYSIS" \
                --lambda_iso=$LAMBDA_ISO \
                --lambda_iso_B=$LAMBDA_ISO_B \
                --iso_reg_sample_size=512 \
                --hidden_size=$HIDDEN_SIZE \
                --exp_seeds="$EXP_SEEDS"

            if [ $? -ne 0 ]; then
                echo "  ERROR: training failed (${DATASET}, fusion_gate_init=${FUSION_GATE_INIT})"
                continue
            fi
            echo "  OK: training done (${DATASET}, fusion_gate_init=${FUSION_GATE_INIT})"
        done
    fi
done

echo ""
echo "DONE: all finished! Time: $(date)"
