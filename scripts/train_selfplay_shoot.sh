#!/bin/sh
# 1v1 带弹端到端直接控制自博弈训练脚本（与 train_selfplay.sh 接口与超参 1:1 对齐）
# 纯 PPO（单帧 MLP）：   sh scripts/train_selfplay_shoot.sh ppo-mlp [clean|radar]
# PPO + GRU：            sh scripts/train_selfplay_shoot.sh ppo-gru [clean|radar]
# PPO + IGRU：           sh scripts/train_selfplay_shoot.sh ppo-igru [clean|radar]
# PPO + 注意力：         sh scripts/train_selfplay_shoot.sh ppo-attention [clean|radar]
# PPO + GRU + 注意力：   sh scripts/train_selfplay_shoot.sh ppo-gru-attention [clean|radar]
# SPO（单帧 MLP）：      sh scripts/train_selfplay_shoot.sh spo-mlp [clean|radar]
# SPO + GRU：            sh scripts/train_selfplay_shoot.sh spo-gru [clean|radar]
# SPO + IGRU：           sh scripts/train_selfplay_shoot.sh spo-igru [clean|radar]
# SPO + 注意力：         sh scripts/train_selfplay_shoot.sh spo-attention [clean|radar]
# SPO + GRU + 注意力：   sh scripts/train_selfplay_shoot.sh spo-gru-attention [clean|radar]
# 自博弈算法切换（默认 fsp，可选 sp|fsp|pfsp|mix_pfsp）：
#   SELFPLAY_ALGO=mix_pfsp sh scripts/train_selfplay_shoot.sh spo-igru clean
#   sh scripts/train_selfplay_shoot.sh spo-igru radar --selfplay-algorithm mix_pfsp
#
# 说明：
# - clean 无雷达退化；radar 开启机载火控雷达航迹退化（--combat-radar-degradation）。
# - 默认启用导弹发射先验（--use-prior），可通过环境变量 USE_PRIOR=0 关闭。
# - 支持环境变量覆盖：SEED、NUM_ENV_STEPS、SELFPLAY_ALGO、N_CHOOSE_OPPONENTS、USE_PRIOR、EXP_NAME。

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
scenario="1v1/ShootMissile/Selfplay"
algo="ppo"
variant="${pos1:-spo-igru}"
observation="${pos2:-clean}"
seed="${SEED:-1}"
num_env_steps="${NUM_ENV_STEPS:-1e8}"
selfplay_algo="${cli_selfplay_algo:-${SELFPLAY_ALGO:-fsp}}"
use_prior="${USE_PRIOR:-1}"

case "$variant" in
    ppo-mlp)
        policy_loss="clip"
        set -- --memory-encoder mlp --hidden-size "128 128"
        ;;
    ppo-gru|ppo-igru)
        policy_loss="clip"
        encoder="${variant#ppo-}"
        set -- --memory-encoder "$encoder" --hidden-size "128 128" \
            --recurrent-hidden-size 128 --recurrent-hidden-layers 1 \
            --data-chunk-length 10
        ;;
    ppo-attention)
        policy_loss="clip"
        set -- --memory-encoder temporal_attention \
            --history-length 16 --attention-hidden-size 128 --attention-heads 4
        ;;
    ppo-gru-attention)
        policy_loss="clip"
        set -- --memory-encoder gru_attention --hidden-size "128 128" \
            --recurrent-hidden-size 128 --recurrent-hidden-layers 1 \
            --history-length 16 --attention-hidden-size 128 --attention-heads 4 \
            --data-chunk-length 10
        ;;
    spo-mlp)
        policy_loss="spo"
        set -- --memory-encoder mlp --hidden-size "128 128"
        ;;
    spo-gru|spo-igru)
        policy_loss="spo"
        encoder="${variant#spo-}"
        set -- --memory-encoder "$encoder" --hidden-size "128 128" \
            --recurrent-hidden-size 128 --recurrent-hidden-layers 1 \
            --data-chunk-length 10
        ;;
    spo-attention)
        policy_loss="spo"
        set -- --memory-encoder temporal_attention \
            --history-length 16 --attention-hidden-size 128 --attention-heads 4
        ;;
    spo-gru-attention)
        policy_loss="spo"
        set -- --memory-encoder gru_attention --hidden-size "128 128" \
            --recurrent-hidden-size 128 --recurrent-hidden-layers 1 \
            --history-length 16 --attention-hidden-size 128 --attention-heads 4 \
            --data-chunk-length 10
        ;;
    *)
        echo "用法：$0 {ppo-mlp|ppo-gru|ppo-igru|ppo-attention|ppo-gru-attention|spo-mlp|spo-gru|spo-igru|spo-attention|spo-gru-attention} [clean|radar] [--selfplay-algorithm sp|fsp|pfsp|mix_pfsp]" >&2
        exit 2
        ;;
esac

case "$observation" in
    clean)
        obs_tag="clean"
        ;;
    radar)
        obs_tag="radar"
        set -- "$@" --combat-radar-degradation
        ;;
    *)
        echo "带弹场景观测模式须为 clean 或 radar" >&2
        exit 2
        ;;
esac

if [ "$use_prior" != "0" ]; then
    set -- "$@" --use-prior
fi

n_choose_opponents="${N_CHOOSE_OPPONENTS:-4}"
if [ "$selfplay_algo" = "fsp" ]; then
    default_exp="1v1_shoot_${variant}_${obs_tag}_${num_env_steps}"
else
    default_exp="1v1_shoot_${variant}_${obs_tag}_${selfplay_algo}_${num_env_steps}"
fi
exp="${EXP_NAME:-$default_exp}"

echo "env=${env}, scenario=${scenario}, algo=${algo}, selfplay=${selfplay_algo}, policy_loss=${policy_loss}, exp=${exp}, seed=${seed}, obs=${observation}, use_prior=${use_prior}, opponents=${n_choose_opponents}"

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
