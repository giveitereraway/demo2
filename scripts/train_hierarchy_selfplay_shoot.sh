#!/bin/sh
# 1v1 带弹纯子目标分层自博弈训练脚本（Tuple([MultiDiscrete([7, 9, 5]), Discrete(2)])，原生激活 D=4 的 SPO-Geo）
# PPO + GRU：  sh scripts/train_hierarchy_selfplay_shoot.sh ppo-gru [clean|radar] [seed] [lowlevel_actor_path]
# SPO + IGRU： sh scripts/train_hierarchy_selfplay_shoot.sh spo-igru [clean|radar] [seed] [lowlevel_actor_path]
#
# 自博弈算法切换（默认 fsp，可选 sp|fsp|pfsp|mix_pfsp；第四章主实验建议传 --selfplay-algorithm mix_pfsp）：
#   sh scripts/train_hierarchy_selfplay_shoot.sh spo-igru clean 1 --selfplay-algorithm mix_pfsp
#   sh scripts/train_hierarchy_selfplay_shoot.sh spo-igru radar 1 --selfplay-algorithm mix_pfsp
#
# 说明：
# - clean 无雷达退化；radar 开启机载火控雷达航迹退化（--combat-radar-degradation）。
# - 默认启用导弹发射先验（--use-prior），可通过环境变量 USE_PRIOR=0 关闭。
# - 支持环境变量覆盖：SEED、LOWLEVEL_ACTOR_PATH、NUM_ENV_STEPS、PPO_EPOCH、NUM_MINI_BATCH、ENTROPY_COEF、SELFPLAY_ALGO、
#   N_CHOOSE_OPPONENTS、N_EVAL_ROLLOUT_THREADS、EVAL_EPISODES、HISTORY_LENGTH、USE_PRIOR、EXP_NAME。

usage() {
    echo "用法：$0 {ppo-mlp|ppo-gru|ppo-igru|ppo-attention|ppo-gru-attention|spo-mlp|spo-gru|spo-igru|spo-attention|spo-gru-attention} [clean|radar] [seed] [lowlevel_actor_path] [--lowlevel-actor-path <path>] [--selfplay-algorithm <algo>]"
}

caller_pwd="$(pwd)"
cd "$(dirname "$0")" || exit 1

pos_count=0
pos1=""
pos2=""
pos3=""
pos4=""
cli_lowlevel_actor_path=""
cli_selfplay_algo=""
parse_options=1

while [ $# -gt 0 ]; do
    if [ "$parse_options" -eq 1 ]; then
        case "$1" in
            -h|--help)
                usage
                exit 0
                ;;
            --lowlevel-actor-path)
                if [ $# -lt 2 ] || [ -z "$2" ]; then
                    echo "错误：--lowlevel-actor-path 需要提供非空权重文件路径" >&2
                    usage >&2
                    exit 2
                fi
                cli_lowlevel_actor_path="$2"
                shift 2
                continue
                ;;
            --lowlevel-actor-path=*)
                cli_lowlevel_actor_path="${1#--lowlevel-actor-path=}"
                if [ -z "$cli_lowlevel_actor_path" ]; then
                    echo "错误：--lowlevel-actor-path 需要提供非空权重文件路径" >&2
                    usage >&2
                    exit 2
                fi
                shift
                continue
                ;;
            --selfplay-algorithm)
                if [ $# -lt 2 ] || [ -z "$2" ]; then
                    echo "错误：--selfplay-algorithm 需要提供算法名称（sp|fsp|pfsp|mix_pfsp）" >&2
                    usage >&2
                    exit 2
                fi
                cli_selfplay_algo="$2"
                shift 2
                continue
                ;;
            --selfplay-algorithm=*)
                cli_selfplay_algo="${1#--selfplay-algorithm=}"
                if [ -z "$cli_selfplay_algo" ]; then
                    echo "错误：--selfplay-algorithm 需要提供算法名称（sp|fsp|pfsp|mix_pfsp）" >&2
                    usage >&2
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
                usage >&2
                exit 2
                ;;
        esac
    fi

    pos_count=$((pos_count + 1))
    case "$pos_count" in
        1) pos1="$1" ;;
        2) pos2="$1" ;;
        3) pos3="$1" ;;
        4) pos4="$1" ;;
        *)
            echo "错误：多余的位置参数 $1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

variant="${pos1:-spo-igru}"
observation="${pos2:-clean}"
seed="${SEED:-${pos3:-1}}"
if [ -n "$cli_lowlevel_actor_path" ]; then
    lowlevel_actor_path="$cli_lowlevel_actor_path"
elif [ -n "$pos4" ]; then
    lowlevel_actor_path="$pos4"
else
    lowlevel_actor_path="${LOWLEVEL_ACTOR_PATH:-}"
fi

# 切换目录前调用方传入的相对路径优先按调用时工作目录展开，避免 cd scripts 后路径失效。
if [ -n "$lowlevel_actor_path" ]; then
    case "$lowlevel_actor_path" in
        /*|[A-Za-z]:/*|[A-Za-z]:\\*|~*)
            ;;
        *)
            if [ -e "$caller_pwd/$lowlevel_actor_path" ]; then
                lowlevel_actor_path="$caller_pwd/$lowlevel_actor_path"
            fi
            ;;
    esac
fi

num_env_steps="${NUM_ENV_STEPS:-1e8}"
ppo_epoch="${PPO_EPOCH:-4}"
num_mini_batch="${NUM_MINI_BATCH:-5}"
entropy_coef="${ENTROPY_COEF:-2.5e-3}"
selfplay_algo="${cli_selfplay_algo:-${SELFPLAY_ALGO:-fsp}}"
n_choose_opponents="${N_CHOOSE_OPPONENTS:-4}"
n_eval_rollout_threads="${N_EVAL_ROLLOUT_THREADS:-8}"
eval_episodes="${EVAL_EPISODES:-32}"
history_length="${HISTORY_LENGTH:-16}"
use_prior="${USE_PRIOR:-1}"

env="SingleCombat"
scenario="1v1/ShootMissile/HierarchySelfplay"
algo="ppo"

case "$variant" in
    ppo-mlp)
        policy_loss="clip"
        encoder="mlp"
        set -- --memory-encoder mlp --hidden-size "128 128"
        ;;
    ppo-gru)
        policy_loss="clip"
        encoder="gru"
        set -- --memory-encoder gru --hidden-size "128 128" \
            --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 10
        ;;
    ppo-igru)
        policy_loss="clip"
        encoder="igru"
        set -- --memory-encoder igru --hidden-size "128 128" \
            --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 10
        ;;
    ppo-attention)
        policy_loss="clip"
        encoder="temporal_attention"
        set -- --memory-encoder temporal_attention \
            --history-length "$history_length" --attention-hidden-size 128 --attention-heads 4
        ;;
    ppo-gru-attention)
        policy_loss="clip"
        encoder="gru_attention"
        set -- --memory-encoder gru_attention --hidden-size "128 128" \
            --recurrent-hidden-size 128 --recurrent-hidden-layers 1 \
            --history-length "$history_length" --attention-hidden-size 128 --attention-heads 4 \
            --data-chunk-length 10
        ;;
    spo-mlp)
        policy_loss="spo"
        encoder="mlp"
        set -- --memory-encoder mlp --hidden-size "128 128"
        ;;
    spo-gru)
        policy_loss="spo"
        encoder="gru"
        set -- --memory-encoder gru --hidden-size "128 128" \
            --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 10
        ;;
    spo-igru)
        policy_loss="spo"
        encoder="igru"
        set -- --memory-encoder igru --hidden-size "128 128" \
            --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 10
        ;;
    spo-attention)
        policy_loss="spo"
        encoder="temporal_attention"
        set -- --memory-encoder temporal_attention \
            --history-length "$history_length" --attention-hidden-size 128 --attention-heads 4
        ;;
    spo-gru-attention)
        policy_loss="spo"
        encoder="gru_attention"
        set -- --memory-encoder gru_attention --hidden-size "128 128" \
            --recurrent-hidden-size 128 --recurrent-hidden-layers 1 \
            --history-length "$history_length" --attention-hidden-size 128 --attention-heads 4 \
            --data-chunk-length 10
        ;;
    *)
        usage >&2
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

if [ -n "$lowlevel_actor_path" ]; then
    set -- "$@" --lowlevel-actor-path "$lowlevel_actor_path"
fi

if [ "$selfplay_algo" = "fsp" ]; then
    default_exp="1v1_hier_shoot_${variant}_${obs_tag}_${num_env_steps}"
else
    default_exp="1v1_hier_shoot_${variant}_${obs_tag}_${selfplay_algo}_${num_env_steps}"
fi
exp="${EXP_NAME:-$default_exp}"
lowlevel_display="${lowlevel_actor_path:-envs/JSBSim/model/actor_heading.pt (default)}"

echo "env=${env}, scenario=${scenario}, algo=${algo}, selfplay=${selfplay_algo}, policy_loss=${policy_loss}, encoder=${encoder}, obs=${observation}, use_prior=${use_prior}, exp=${exp}, seed=${seed}, lowlevel=${lowlevel_display}, opponents=${n_choose_opponents}, ppo_epoch=${ppo_epoch}, num_mini_batch=${num_mini_batch}, entropy_coef=${entropy_coef}, eval=${n_eval_rollout_threads}x${eval_episodes}"

. ./train/device.sh || exit 1
run_jsbsim_training \
    --env-name "$env" --algorithm-name "$algo" --scenario-name "$scenario" --experiment-name "$exp" \
    --seed "$seed" --n-training-threads 1 --n-rollout-threads 32 \
    --log-interval 1 --save-interval 10 \
    --use-selfplay --selfplay-algorithm "$selfplay_algo" --n-choose-opponents "$n_choose_opponents" \
    --use-eval --n-eval-rollout-threads "$n_eval_rollout_threads" --eval-interval 10 --eval-episodes "$eval_episodes" \
    --num-mini-batch "$num_mini_batch" --buffer-size 3000 --num-env-steps "$num_env_steps" \
    --policy-loss "$policy_loss" \
    --lr 3e-4 --gamma 0.99 --ppo-epoch "$ppo_epoch" --clip-param 0.2 --max-grad-norm 2 --entropy-coef "$entropy_coef" \
    "$@" \
    --act-hidden-size "128 128" \
    --user-name "sf"
