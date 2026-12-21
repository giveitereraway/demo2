#!/bin/sh
# 第四章带导弹 1v1 双时间尺度分层空战训练脚本（MT-SPO-IGRU, K=4）
# 用法：
#   LOWLEVEL_ACTOR_PATH="scripts/results/SingleControl/1/heading_agile_v2_2/ppo/heading_agile_v2_2_spo_igru/run1/actor_tracking_best.pt" \
#   USE_CUDA=1 sh scripts/train_mt_selfplay_shoot.sh spo-igru radar
#
# 说明：
# - 默认 USE_PRIOR=0（关闭 --use-prior 强制确定性贪心，启用完整随机探索，与端到端对比保持一致）；
# - 默认 NUM_ENV_STEPS=25056000 宏步（等价约 1e8 个 0.2s 物理仿真步），BUFFER_SIZE=750，GAMMA=0.96，ENTROPY_COEF=3e-3。

cd "$(dirname "$0")" || exit 1

lowlevel_actor_path="${LOWLEVEL_ACTOR_PATH:-}"
cli_selfplay_algo=""
model_dir="${MODEL_DIR:-}"
restore_tag="${RESTORE_TAG:-latest}"
use_prior="${USE_PRIOR:-0}"
pos_count=0
pos1=""
pos2=""

while [ $# -gt 0 ]; do
    case "$1" in
        --lowlevel-actor-path)
            lowlevel_actor_path="$2"
            shift 2
            continue
            ;;
        --lowlevel-actor-path=*)
            lowlevel_actor_path="${1#--lowlevel-actor-path=}"
            shift
            continue
            ;;
        --selfplay-algorithm)
            cli_selfplay_algo="$2"
            shift 2
            continue
            ;;
        --selfplay-algorithm=*)
            cli_selfplay_algo="${1#--selfplay-algorithm=}"
            shift
            continue
            ;;
        --model-dir)
            model_dir="$2"
            shift 2
            continue
            ;;
        --model-dir=*)
            model_dir="${1#--model-dir=}"
            shift
            continue
            ;;
        -*)
            echo "错误：未知参数 $1" >&2
            exit 2
            ;;
    esac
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

if [ -z "$lowlevel_actor_path" ]; then
    echo "错误：必须通过 --lowlevel-actor-path 或 LOWLEVEL_ACTOR_PATH 指定配套底层飞控权重（如 V2.1 actor_tracking_best.pt）" >&2
    exit 2
fi

env="SingleCombat"
scenario="${SCENARIO_NAME:-1v1/ShootMissile/MTSelfplay}"
algo="ppo"
variant="${pos1:-spo-igru}"
observation="${pos2:-radar}"
seed="${SEED:-1}"
num_env_steps="${NUM_ENV_STEPS:-25056000}"
buffer_size="${BUFFER_SIZE:-750}"
gamma="${GAMMA:-0.96059601}"
entropy_coef="${ENTROPY_COEF:-3e-3}"
selfplay_algo="${cli_selfplay_algo:-${SELFPLAY_ALGO:-fsp}}"
n_choose_opponents="${N_CHOOSE_OPPONENTS:-4}"

case "$variant" in
    spo-igru|spo-gru)
        policy_loss="spo"
        encoder="${variant#spo-}"
        ;;
    ppo-igru|ppo-gru)
        policy_loss="clip"
        encoder="${variant#ppo-}"
        ;;
    *)
        echo "用法：$0 {spo-igru|spo-gru|ppo-igru|ppo-gru} [clean|radar] --lowlevel-actor-path <path>" >&2
        exit 2
        ;;
esac

set -- --memory-encoder "$encoder" --hidden-size "128 128" \
    --recurrent-hidden-size 128 --recurrent-hidden-layers 1 \
    --data-chunk-length 10 --lowlevel-actor-path "$lowlevel_actor_path"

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
if [ -n "$model_dir" ]; then
    set -- "$@" --model-dir "$model_dir" --restore-tag "$restore_tag"
fi

default_exp="1v1_mt_shoot_${variant}_${obs_tag}_${selfplay_algo}_1e8phys"
exp="${EXP_NAME:-$default_exp}"

echo "env=${env}, scenario=${scenario}, algo=${algo}, selfplay=${selfplay_algo}, policy_loss=${policy_loss}, exp=${exp}, seed=${seed}, obs=${observation}, use_prior=${use_prior}, macro_steps=${num_env_steps}, lowlevel=${lowlevel_actor_path}"

. ./train/device.sh || exit 1
run_jsbsim_training \
    --env-name "$env" --algorithm-name "$algo" --scenario-name "$scenario" --experiment-name "$exp" \
    --seed "$seed" --n-training-threads 4 --n-rollout-threads 32 \
    --log-interval 1 --save-interval 10 \
    --use-selfplay --selfplay-algorithm "$selfplay_algo" --n-choose-opponents "$n_choose_opponents" \
    --use-eval --n-eval-rollout-threads 8 --eval-interval 10 --eval-episodes 32 \
    --num-mini-batch 5 --buffer-size "$buffer_size" --num-env-steps "$num_env_steps" \
    --policy-loss "$policy_loss" \
    --lr 3e-4 --gamma "$gamma" --ppo-epoch 4 --clip-param 0.2 --max-grad-norm 2 --entropy-coef "$entropy_coef" \
    "$@" \
    --act-hidden-size "128 128" \
    --user-name "sf"
