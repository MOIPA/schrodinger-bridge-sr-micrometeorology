#!/bin/bash -l
# les100m · 提交整条串行链(冒烟通过后手动执行一次):
#   y0 评估(CPU,立即) ┐
#   A1 训练(GPU,立即) ┘→ A1 评估 → A2 训练 → A2 评估 → bootstrap
# 依赖全部 afterok:任何一环非零退出,链条停住(sbatch 不会续跑失败下游)。
# 重复执行会再次提交整链 —— 续训场景请只补提交缺的环节。
set -e
OPS=/data/users/tangziqing/sbr/sidequest_les100m/ops
cd "$OPS"
mkdir -p ../logs

j_y0=$(sbatch --parsable sb_10_eval_y0.sh)
j_a1tr=$(sbatch --parsable sb_20_train_a1.sh)
j_a1ev=$(sbatch --parsable --dependency=afterok:${j_a1tr} sb_30_eval_a1.sh)
j_a2tr=$(sbatch --parsable --dependency=afterok:${j_a1ev} sb_40_train_a2.sh)
j_a2ev=$(sbatch --parsable --dependency=afterok:${j_a2tr} sb_50_eval_a2.sh)
j_boot=$(sbatch --parsable --dependency=afterok:${j_y0}:${j_a2ev} sb_60_bootstrap.sh)

echo "已提交链:"
echo "  y0_eval=${j_y0} (CPU)"
echo "  a1_train=${j_a1tr} (GPU)"
echo "  a1_eval=${j_a1ev} (afterok ${j_a1tr})"
echo "  a2_train=${j_a2tr} (afterok ${j_a1ev})"
echo "  a2_eval=${j_a2ev} (afterok ${j_a2tr})"
echo "  bootstrap=${j_boot} (afterok ${j_y0}:${j_a2ev})"
