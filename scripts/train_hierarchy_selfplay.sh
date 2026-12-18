#!/bin/sh
# 1v1 无武器子目标分层自博弈训练脚本（默认 1v1/NoWeapon/HierarchySelfplayKeep，MultiDiscrete([6, 6, 4])，按动作熵比例校准 entropy_coef=2.5e-3）
# 可选端到端混合对手池（兼容 sp|fsp|pfsp|mix_pfsp，默认自博弈算法仍为 fsp，需用 mix_pfsp 请显式传 --selfplay-algorithm mix_pfsp）：
#   sh scripts/train_hierarchy_selfplay.sh spo-igru radar 1 <底层权重> --keep-opponent-dir <端到端运行目录> [--selfplay-algorithm mix_pfsp]
# 续训时另传 --model-dir <分层运行目录>，NUM_ENV_STEPS 仍为原定总步数。
# 纯 PPO（单帧 MLP）：   sh scripts/train_hierarchy_selfplay.sh ppo-mlp [clean|mixed|radar|joint] [seed] [lowlevel_actor_path]
# PPO + GRU：            sh scripts/train_hierarchy_selfplay.sh ppo-gru [clean|mixed|radar|joint] [seed] [lowlevel_actor_path]
# PPO + IGRU：           sh scripts/train_hierarchy_selfplay.sh ppo-igru [clean|mixed|radar|joint] [seed] [lowlevel_actor_path]
# PPO + 注意力：         sh scripts/train_hierarchy_selfplay.sh ppo-attention [clean|mixed|radar|joint] [seed] [lowlevel_actor_path]
# PPO + GRU + 注意力：   sh scripts/train_hierarchy_selfplay.sh ppo-gru-attention [clean|mixed|radar|joint] [seed] [lowlevel_actor_path]
# SPO（单帧 MLP）：      sh scripts/train_hierarchy_selfplay.sh spo-mlp [clean|mixed|radar|joint] [seed] [lowlevel_actor_path]
# SPO + GRU：            sh scripts/train_hierarchy_selfplay.sh spo-gru [clean|mixed|radar|joint] [seed] [lowlevel_actor_path]
# SPO + IGRU：           sh scripts/train_hierarchy_selfplay.sh spo-igru [clean|mixed|radar|joint] [seed] [lowlevel_actor_path]
# SPO + 注意力：         sh scripts/train_hierarchy_selfplay.sh spo-attention [clean|mixed|radar|joint] [seed] [lowlevel_actor_path]
# SPO + GRU + 注意力：   sh scripts/train_hierarchy_selfplay.sh spo-gru-attention [clean|mixed|radar|joint] [seed] [lowlevel_actor_path]
#
# 自博弈算法切换（默认 fsp，可选 sp|fsp|pfsp|mix_pfsp；第四章主实验建议传 --selfplay-algorithm mix_pfsp）：
#   sh scripts/train_hierarchy_selfplay.sh spo-igru radar 1 --selfplay-algorithm mix_pfsp
#   SELFPLAY_ALGO=mix_pfsp sh scripts/train_hierarchy_selfplay.sh ppo-gru radar 1
#
# 自定义底层控制器权重（优先级：--lowlevel-actor-path > 第 4 位置参数 > LOWLEVEL_ACTOR_PATH > 默认 actor_heading.pt）：
#   sh scripts/train_hierarchy_selfplay.sh spo-igru radar 1 --lowlevel-actor-path path/to/actor_best.pt --selfplay-algorithm mix_pfsp
#
# 切换动作空间与高度保持锁（高层子目标网格由场景 YAML 决定，默认 [6, 6, 4] 无锁 KEEP）：
#   默认 [6, 6, 4] 无锁：   sh scripts/train_hierarchy_selfplay.sh spo-igru radar 1
#   高度 3s Action Mask 锁：sh scripts/train_hierarchy_selfplay.sh spo-igru radar 1 --keep-hold
#   历史 [7, 9, 5]：        SCENARIO_NAME=1v1/NoWeapon/HierarchySelfplay sh scripts/train_hierarchy_selfplay.sh spo-igru radar 1
#   历史 [3, 5, 3]：        SCENARIO_NAME=1v1/NoWeapon/HierarchySelfplay353 sh scripts/train_hierarchy_selfplay.sh spo-igru radar 1
#
# 说明：
# - clean 无退化；mixed 退化高层本机观测；radar 退化雷达航迹；joint 对两者使用同一退化档位。
# - 支持环境变量覆盖：SEED、LOWLEVEL_ACTOR_PATH、NUM_ENV_STEPS、PPO_EPOCH、NUM_MINI_BATCH、ENTROPY_COEF、SELFPLAY_ALGO（sp|fsp|pfsp|mix_pfsp）、
#   N_CHOOSE_OPPONENTS、N_EVAL_ROLLOUT_THREADS、EVAL_EPISODES、HISTORY_LENGTH、EXP_NAME、SCENARIO_NAME。
# - 换动作空间续训时不能沿用旧权重直接 --model-dir：model_config.json 会校验观测/动作空间并报错。

usage() {
    echo "用法：$0 {ppo-mlp|ppo-gru|ppo-igru|ppo-attention|ppo-gru-attention|spo-mlp|spo-gru|spo-igru|spo-attention|spo-gru-attention} [clean|mixed|radar|joint] [seed] [lowlevel_actor_path] [--lowlevel-actor-path <path>] [--selfplay-algorithm <algo>] [--keep-hold|--keep-hold-v2] [--keep-opponent-dir <端到端运行目录>] [--model-dir <分层续训目录>]"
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
cli_keep_hold=0
keep_dir=""
resume_dir=""
parse_options=1

while [ $# -gt 0 ]; do
    if [ "$parse_options" -eq 1 ]; then
        case "$1" in
            -h|--help)
                usage
                exit 0
                ;;
            --keep-hold|--keep-hold-v2)
                if [ "$cli_keep_hold" -ne 0 ]; then usage >&2; exit 2; fi
                if [ "$1" = "--keep-hold-v2" ]; then cli_keep_hold=2; else cli_keep_hold=1; fi
                shift
                continue
                ;;
            --keep-opponent-dir|--model-dir)
                if [ -z "${2:-}" ]; then usage >&2; exit 2; fi
                case "$2" in
                    /*|[A-Za-z]:/*|[A-Za-z]:\\*) run_path="$2" ;;
                    *) run_path="$caller_pwd/$2" ;;
                esac
                if [ "$1" = "--keep-opponent-dir" ]; then keep_dir="$run_path"; else resume_dir="$run_path"; fi
                shift 2
                continue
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

env="SingleCombat"
# 默认 [6, 6, 4] 无锁 KEEP 场景；--keep-hold 切至高度 3s Action Mask 场景 HierarchySelfplayKeepHold；
# SCENARIO_NAME 也可显式指定 HierarchySelfplayKeepHold、[7, 9, 5]（HierarchySelfplay）或 [3, 5, 3]（HierarchySelfplay353）。
if [ "$cli_keep_hold" -eq 2 ]; then
    scenario="1v1/NoWeapon/HierarchySelfplayKeepHoldV2"
elif [ "$cli_keep_hold" -eq 1 ]; then
    scenario="1v1/NoWeapon/HierarchySelfplayKeepHold"
else
    scenario="${SCENARIO_NAME:-1v1/NoWeapon/HierarchySelfplayKeep}"
fi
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
    mixed)
        obs_tag="ownship_mixed"
        set -- "$@" --selfplay-ownship-degradation
        ;;
    radar)
        obs_tag="radar"
        set -- "$@" --combat-radar-degradation
        ;;
    joint)
        obs_tag="joint"
        set -- "$@" --selfplay-joint-degradation
        ;;
    *)
        echo "观测模式须为 clean、mixed、radar 或 joint" >&2
        exit 2
        ;;
esac

if [ -n "$lowlevel_actor_path" ]; then
    set -- "$@" --lowlevel-actor-path "$lowlevel_actor_path"
fi

if [ -n "$keep_dir" ]; then
    case "$scenario" in
        1v1/NoWeapon/HierarchySelfplayKeep|1v1/NoWeapon/HierarchySelfplayKeepHold|1v1/NoWeapon/HierarchySelfplayKeepHoldV2)
            ;;
        *)
            scenario="1v1/NoWeapon/HierarchySelfplayKeep"
            ;;
    esac
    set -- "$@" --keep-opponent-dir "$keep_dir"
fi
if [ -n "$resume_dir" ]; then
    set -- "$@" --model-dir "$resume_dir"
fi

if [ "$selfplay_algo" = "fsp" ]; then
    default_exp="1v1_hier_${variant}_${obs_tag}_${num_env_steps}"
else
    default_exp="1v1_hier_${variant}_${obs_tag}_${selfplay_algo}_${num_env_steps}"
fi
if [ "$scenario" = "1v1/NoWeapon/HierarchySelfplayKeepHoldV2" ]; then
    if [ -z "$lowlevel_actor_path" ]; then
        echo "KeepHoldV2 须显式提供 --lowlevel-actor-path 指定配套的 V2 底层权重" >&2
        exit 2
    fi
    default_exp="keep_hold_v2_${default_exp}"
elif [ "$scenario" = "1v1/NoWeapon/HierarchySelfplayKeepHold" ]; then
    default_exp="keep_hold_${default_exp}"
elif [ "$scenario" = "1v1/NoWeapon/HierarchySelfplayKeep" ]; then
    default_exp="keep_${default_exp}"
fi
exp="${EXP_NAME:-$default_exp}"
lowlevel_display="${lowlevel_actor_path:-envs/JSBSim/model/actor_heading.pt (default)}"

echo "env=${env}, scenario=${scenario}, algo=${algo}, selfplay=${selfplay_algo}, policy_loss=${policy_loss}, encoder=${encoder}, obs=${observation}, exp=${exp}, seed=${seed}, lowlevel=${lowlevel_display}, opponents=${n_choose_opponents}, ppo_epoch=${ppo_epoch}, num_mini_batch=${num_mini_batch}, entropy_coef=${entropy_coef}, eval=${n_eval_rollout_threads}x${eval_episodes}"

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
