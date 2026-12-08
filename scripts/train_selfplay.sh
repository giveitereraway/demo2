#!/bin/sh
# 纯 PPO（单帧 MLP）：sh train_selfplay.sh ppo-mlp
# PPO + GRU：	sh train_selfplay.sh ppo-gru [clean|mixed|radar|joint]
# PPO + IGRU：	sh train_selfplay.sh ppo-igru [clean|mixed|radar|joint]
# PPO + 注意力：	sh train_selfplay.sh ppo-attention [clean|mixed|radar|joint]
# SPO（单帧 MLP）：sh train_selfplay.sh spo-mlp [clean|mixed|radar|joint]
# SPO + GRU：	sh train_selfplay.sh spo-gru [clean|mixed|radar|joint]
# SPO + IGRU：	sh train_selfplay.sh spo-igru [clean|mixed|radar|joint]
# SPO + 注意力：	sh train_selfplay.sh spo-attention [clean|mixed|radar|joint]
# 自博弈算法切换（默认 fsp，可选 sp|fsp|pfsp|mix_pfsp）：
#   SELFPLAY_ALGO=mix_pfsp sh train_selfplay.sh spo-igru radar
#   sh train_selfplay.sh spo-igru radar --selfplay-algorithm mix_pfsp

cd "$(dirname "$0")" || exit 1

cli_selfplay_algo=""
pos_count=0
pos1=""
pos2=""
parse_options=1

while [ $# -gt 0 ]; do
    if [ "$parse_options" -eq 1 ]; then
        case "$1" in
            --selfplay-algorithm)
                if [ $# -lt 2 ] || [ -z "$2" ]; then
                    echo "错误：--selfplay-algorithm 需要指定算法名称（sp|fsp|pfsp|mix_pfsp）" >&2
                    exit 2
                fi
                cli_selfplay_algo="$2"
                shift 2
                continue
                ;;
            --selfplay-algorithm=*)
                cli_selfplay_algo="${1#--selfplay-algorithm=}"
                if [ -z "$cli_selfplay_algo" ]; then
                    echo "错误：--selfplay-algorithm 需要指定算法名称（sp|fsp|pfsp|mix_pfsp）" >&2
                    exit 2
                fi
                shift
                continue
                ;;
            --)
                parse_options=0
                shift
                continue
                ;;
            -*)
                echo "错误：未知参数 $1" >&2
                exit 2
                ;;
        esac
    fi
    pos_count=$((pos_count + 1))
    case "$pos_count" in
        1) pos1="$1" ;;
        2) pos2="$1" ;;
        *)
            echo "错误：多余的位置参数 $1" >&2
            exit 2
            ;;
    esac
    shift
done

env="SingleCombat"
scenario="1v1/NoWeapon/Selfplay"
algo="ppo"
variant="${pos1:-ppo-attention}"
observation="${pos2:-clean}"
seed="${SEED:-1}"
num_env_steps="${NUM_ENV_STEPS:-1e8}"
selfplay_algo="${cli_selfplay_algo:-${SELFPLAY_ALGO:-fsp}}"

case "$variant" in
    ppo-mlp)
        policy_loss="clip"
        exp="1v1_ppo_mlp_d128_2e8"
        set -- --memory-encoder mlp --hidden-size "128 128"
        ;;
    ppo-gru|ppo-igru)
        policy_loss="clip"
        encoder="${variant#ppo-}"
        exp="1v1_ppo_${encoder}_d128_2e8"
        set -- --memory-encoder "$encoder" --hidden-size "128 128" \
            --recurrent-hidden-size 128 --recurrent-hidden-layers 1 \
            --data-chunk-length 10
        ;;
    ppo-attention)
        policy_loss="clip"
        exp="1v1_ppo_attention_h16_d128_2e8"
        set -- --memory-encoder temporal_attention \
            --history-length 16 --attention-hidden-size 128 --attention-heads 4
        ;;
    spo-mlp)
        policy_loss="spo"
        exp="1v1_spo_mlp_d128_2e8"
        set -- --memory-encoder mlp --hidden-size "128 128"
        ;;
    spo-gru|spo-igru)
        policy_loss="spo"
        encoder="${variant#spo-}"
        exp="1v1_spo_${encoder}_d128_2e8"
        set -- --memory-encoder "$encoder" --hidden-size "128 128" \
            --recurrent-hidden-size 128 --recurrent-hidden-layers 1 \
            --data-chunk-length 10
        ;;
    spo-attention)
        policy_loss="spo"
        exp="1v1_spo_attention_h16_d128_2e8"
        set -- --memory-encoder temporal_attention \
            --history-length 16 --attention-hidden-size 128 --attention-heads 4
        ;;
    *)
        echo "用法：$0 {ppo-mlp|ppo-gru|ppo-igru|ppo-attention|spo-mlp|spo-gru|spo-igru|spo-attention} [clean|mixed|radar|joint] [--selfplay-algorithm sp|fsp|pfsp|mix_pfsp]" >&2
        exit 2
        ;;
esac

case "$observation" in
    clean)
        ;;
    mixed)
        exp="1v1_${variant}_ownship_mixed_${num_env_steps}"
        set -- "$@" --selfplay-ownship-degradation
        ;;
    radar)
        exp="1v1_${variant}_radar_${num_env_steps}"
        set -- "$@" --combat-radar-degradation
        ;;
    joint)
        exp="1v1_${variant}_joint_${num_env_steps}"
        set -- "$@" --selfplay-joint-degradation
        ;;
    *)
        echo "观测模式须为 clean、mixed、radar 或 joint" >&2
        exit 2
        ;;
esac

n_choose_opponents="${N_CHOOSE_OPPONENTS:-4}"
exp="${EXP_NAME:-$exp}"

echo "env=${env}, scenario=${scenario}, algo=${algo}, selfplay=${selfplay_algo}, policy_loss=${policy_loss}, exp=${exp}, seed=${seed}, obs=${observation}, opponents=${n_choose_opponents}"

. ./train/device.sh || exit 1
run_jsbsim_training \
    --env-name "$env" --algorithm-name "$algo" --scenario-name "$scenario" --experiment-name "$exp" \
    --seed "$seed" --n-training-threads 1 --n-rollout-threads 32 \
    --log-interval 1 --save-interval 10 \
    --use-selfplay --selfplay-algorithm "$selfplay_algo" --n-choose-opponents "$n_choose_opponents" \
    --use-eval --n-eval-rollout-threads 8 --eval-interval 10 --eval-episodes 32 \
    --num-mini-batch 5 --buffer-size 3000 --num-env-steps "$num_env_steps" \
    --policy-loss "$policy_loss" \
    --lr 3e-4 --gamma 0.99 --ppo-epoch 4 --clip-param 0.2 --max-grad-norm 2 --entropy-coef 1e-3 \
    "$@" \
    --act-hidden-size "128 128" \
    --user-name "sf"
