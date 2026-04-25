#!/bin/bash
# 将 outputs/ 下所有 .pt 文件移动到目标磁盘，原位替换为软链接
set -euo pipefail

SRC_BASE="/apdcephfs/wx_feature/home/cedricnie/develop/causal-forcing-it2v/outputs"
DST_BASE="/apdcephfs_gy8/share_303214315/cedricnie/outputs_it2v_ckpts"

count=0
total=$(find "$SRC_BASE" -name "*.pt" -type f | wc -l)

find "$SRC_BASE" -name "*.pt" -type f | while read -r src; do
    # 计算相对路径
    rel="${src#$SRC_BASE/}"
    dst="$DST_BASE/$rel"
    dst_dir="$(dirname "$dst")"

    count=$((count + 1))
    echo "[$count/$total] Moving: $rel"

    # 创建目标目录
    mkdir -p "$dst_dir"

    # 复制到目标
    cp -a "$src" "$dst"

    # 验证目标文件大小匹配
    src_size=$(stat -c%s "$src")
    dst_size=$(stat -c%s "$dst")
    if [ "$src_size" != "$dst_size" ]; then
        echo "ERROR: Size mismatch for $rel (src=$src_size, dst=$dst_size), skipping deletion"
        continue
    fi

    # 删除原文件，创建软链接
    rm "$src"
    ln -s "$dst" "$src"
    echo "  -> Linked to $dst"
done

echo "Done! All .pt files moved and symlinked."
