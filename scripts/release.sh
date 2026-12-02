#!/usr/bin/env bash
# scripts/release.sh — 发版前的本地闸门（替代 GitHub 上的 ci.yml 门禁）
#
# 为什么把 CI 的 pytest 撤了：
#   GitHub 托管 runner 的环境（gcc 11 + 最新 torch 头文件）和我们开发机
#   （gcc 15 + torch 2.12）不同，构建阶段就会因为 c10::List<SymInt> 的
#   operator!= 找不到而失败——**不是代码错，也不是测试错**，pytest 根本没跑到。
#   与其维护一个长期发红的门禁（会训练人忽略红色），不如把这条闸门放在本地：
#   发版前必须跑通才允许打 tag。
#
# 用法：
#   bash scripts/release.sh            # 只检查 + 跑门禁，不建 tag
#   bash scripts/release.sh --tag      # 门禁通过后创建 annotated tag（不推送）
set -uo pipefail
cd "$(dirname "$0")/.."

DO_TAG=false
[[ "${1:-}" == "--tag" ]] && DO_TAG=true
fail() { echo "❌ $*"; exit 1; }

echo "== 1. 分支与工作区 =="
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
echo "  当前分支: $BRANCH"
[[ -z "$(git status --porcelain)" ]] || fail "工作区不干净，先提交或 stash"

echo "== 2. 版本一致性 =="
VER_SETUP="$(grep -oP 'version="\K[^"]+' setup.py | head -1)"
VER_INIT="$(grep -oP '__version__ = "\K[^"]+' ctpwa/__init__.py | head -1)"
echo "  setup.py=$VER_SETUP  ctpwa/__init__.py=$VER_INIT"
[[ "$VER_SETUP" == "$VER_INIT" ]] || fail "两处版本号不一致"

echo "== 3. CHANGELOG 是否有该版本小节 =="
grep -q "^## \[v${VER_SETUP}\]" CHANGELOG.md || fail "CHANGELOG.md 缺少 '## [v${VER_SETUP}]' 小节"
echo "  已找到 v${VER_SETUP} 小节"

echo "== 4. tag 是否已存在 =="
if git rev-parse -q --verify "refs/tags/v${VER_SETUP}" >/dev/null; then
    fail "tag v${VER_SETUP} 已存在。移动已发布的 tag 会再次触发 build-wheel，请改用新版本号"
fi
echo "  v${VER_SETUP} 尚未打过"

echo "== 5. 本地门禁（CPU 全量 pytest + host 单测 + 三条机械门禁）=="
if ! bash scripts/run_tests_parallel.sh; then fail "门禁未通过，禁止发版"; fi
if ! bash tests/cpu_backend/build_and_run.sh >/dev/null 2>&1; then fail "host 单测未通过"; fi

echo
echo "✅ 全部通过。"
if $DO_TAG; then
    git tag -a "v${VER_SETUP}" -m "v${VER_SETUP}"
    echo "已创建 tag v${VER_SETUP}。推送（只推一次，别再移动）："
    echo "    git push origin v${VER_SETUP}"
else
    echo "需要打 tag 时：bash scripts/release.sh --tag"
fi
