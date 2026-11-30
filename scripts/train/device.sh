# 训练默认使用 CPU，仅在显式请求时启用 CUDA。
run_jsbsim_training() {
    if [ "${USE_CUDA:-0}" = "1" ]; then
        CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${PYTHON:-python}" train/train_jsbsim.py "$@" --cuda
    else
        "${PYTHON:-python}" train/train_jsbsim.py "$@"
    fi
}
