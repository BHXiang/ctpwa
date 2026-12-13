#!/bin/bash
#SBATCH --partition=gpupwa
#SBATCH --qos=pwadedicate
#SBATCH --account=gpupwa
#SBATCH --job-name=toy
#SBATCH --output=slurm-%x-%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8000
# ============================================================================
# toy MC 提交脚本（配合 gen_toy_mc.py）。先激活环境，再 sbatch。
#
#   conda activate ctpwa
#   sbatch toyMC/job_toy.sh                                    # 100 万纯信号
#   sbatch --export=ALL,NEV=10000000,BATCHMAX=1000000,OUT=toyMC/out/toy_10m \
#          toyMC/job_toy.sh                                     # 1000 万
#   sbatch --export=ALL,NEV=537738,BKG=1,OUT=toyMC/out/pseudo toyMC/job_toy.sh
#   sbatch --export=ALL,NEV=100000,PDGIDS="321 -321 333",OUT=toyMC/out/tp \
#          toyMC/job_toy.sh                                     # pdat
#   sbatch --export=ALL,CONFIG=cfg2/config.yml,PARAMS=res/p.pt toyMC/job_toy.sh
#
# 变量（都用 --export=ALL,KEY=VAL 传；不传就用下面的默认值）
#   NEV      产额                MODE     weighted / unweighted
#   OUT      输出前缀            BKG      0=纯信号  1=叠加本底
#   PDGIDS   非空则写 pdat       SEED     固定种子（空=时间戳）
#   THREADS  线程数              BATCHMAX 单批上限（1000 万必须 1000000）
#   CONFIG / PARAMS / EXTRA     换配置、换参数文件、追加任意参数
# ============================================================================

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1     # config/params 都是相对路径

NEV=${NEV:-1000000};       MODE=${MODE:-weighted}
OUT=${OUT:-toyMC/out/toy}; BKG=${BKG:-0}
PDGIDS=${PDGIDS:-};        SEED=${SEED:-}
THREADS=${THREADS:-16};    BATCHMAX=${BATCHMAX:-}
CONFIG=${CONFIG:-config.yml}
PARAMS=${PARAMS:-results/best_params.pt}
EXTRA=${EXTRA:-}

for f in "$CONFIG" "$PARAMS"; do
  [ -f "$f" ] || { echo "缺少文件: $f"; exit 1; }
done
python -c "import ctpwa" 2>/dev/null || { echo "当前 python 没有 ctpwa，先 conda activate ctpwa"; exit 1; }

if [ -n "$PDGIDS" ]; then EXT=pdat; else EXT=dat; fi   # 有 PDG ID 就写 pdat
BASE=${OUT%.dat}; BASE=${BASE%.pdat}

ARGS=(--config "$CONFIG" --params-from "$PARAMS"
      -n "$NEV" --mode "$MODE" --poisson --threads "$THREADS"
      -o "$BASE.$EXT" --stats-json "$BASE.json")

[ "$BKG" = "1" ] || ARGS+=(--no-bkg)        # 原版默认叠本底，纯信号必须显式关
[ -n "$BATCHMAX" ] && ARGS+=(--batch-max "$BATCHMAX")
[ -n "$PDGIDS" ]   && ARGS+=(--pdgids $PDGIDS)   # 不加引号，-321 才当值
[ -n "$SEED" ]     && ARGS+=(--seed "$SEED")
[ -n "$EXTRA" ]    && ARGS+=( $EXTRA )

echo "输出: $BASE.$EXT   (NEV=$NEV MODE=$MODE BKG=$BKG)"
echo "命令: python toyMC/gen_toy_mc.py ${ARGS[*]}"

python -u toyMC/gen_toy_mc.py "${ARGS[@]}"
echo "退出码: $?"
