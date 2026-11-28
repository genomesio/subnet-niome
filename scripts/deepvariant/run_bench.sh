#!/bin/bash
# Run real DeepVariant (WGS model) on benchmark tasks without Docker, using an unpacked image rootfs.
#
#   python3 scripts/deepvariant/pull_image.py /agent/dv-root 1.10.0      # once, ~2.1 GB download
#   scripts/deepvariant/run_bench.sh /agent/dv-root work/bench/bench00 [work/bench/bench01 ...]
#
# Output: <task>/deepvariant.vcf.gz(.tbi). Then score it with the subnet scorer:
#   niome-score --task work/bench/bench00 --calls work/bench/bench00/deepvariant.vcf.gz
# (to compare fine-tuned .dvw weights against stock DeepVariant use scripts/benchmark.py model.dvw)
#
# Works on hosts where mount/unshare are not permitted: instead of mounting /proc, /sys and /dev it
# writes the few files TensorFlow and psutil read. Flags keep the peak under a 1 GB cgroup
# (call_variants batch 32; the default batch of 1024 is OOM-killed) and disable the small model
# (it aborts without a real /proc).
set -euo pipefail
R=$(readlink -f "$1"); shift
HERE=$(cd "$(dirname "$0")/../.." && pwd)
REF=$(readlink -f "${NIOME_REF:-$HERE/resources/cache/GRCh38.fa.gz}")
[ -x "$R/opt/deepvariant/bin/run_deepvariant" ] || { echo "no DeepVariant rootfs at $R" >&2; exit 1; }

mkdir -p "$R/dev/shm" "$R/proc/self/fd" "$R/sys/devices/system/cpu" "$R/data/ref" "$R/tmp"
chmod 1777 "$R/dev/shm" "$R/tmp"
for d in null:3 zero:5 random:8 urandom:9; do
  [ -e "$R/dev/${d%%:*}" ] || mknod -m 666 "$R/dev/${d%%:*}" c 1 "${d##*:}"
done
for f in cpuinfo meminfo stat loadavg uptime version; do cat "/proc/$f" > "$R/proc/$f"; done
cat /proc/self/status > "$R/proc/self/status"; : > "$R/proc/self/maps"
printf 'python3\0' > "$R/proc/self/cmdline"; ln -sfn /usr/bin/python3.10 "$R/proc/self/exe"
for f in possible online present; do cat "/sys/devices/system/cpu/$f" > "$R/sys/devices/system/cpu/$f"; done
for f in GRCh38.fa.gz GRCh38.fa.gz.fai GRCh38.fa.gz.gzi; do
  [ -s "$R/data/ref/$f" ] || cp -L "$(dirname "$REF")/$f" "$R/data/ref/$f"
done

for task in "$@"; do
  name=$(basename "$task"); pub="$task/public"
  [ -d "$pub" ] || pub="$task"
  mkdir -p "$R/data/$name/out"; rm -rf "$R/tmp/$name" "$R/data/$name/out/"*
  cp "$pub/reads.bam" "$pub/reads.bam.bai" "$pub/regions.bed" "$R/data/$name/"
  t0=$(date +%s)
  chroot "$R" /usr/bin/env -i HOME=/tmp TMPDIR=/tmp PATH=/usr/local/bin:/usr/bin:/bin:/opt/deepvariant/bin \
    TF_USE_LEGACY_KERAS=1 /opt/deepvariant/bin/run_deepvariant --model_type=WGS \
    --ref=/data/ref/GRCh38.fa.gz --reads="/data/$name/reads.bam" --regions="/data/$name/regions.bed" \
    --output_vcf="/data/$name/out/deepvariant.vcf.gz" --sample_name=SAMPLE --num_shards=1 \
    --intermediate_results_dir="/tmp/$name" --disable_small_model=true \
    --call_variants_extra_args=batch_size=32 --postprocess_cpus=1 > "$task/deepvariant.log" 2>&1
  cp "$R/data/$name/out/deepvariant.vcf.gz" "$R/data/$name/out/deepvariant.vcf.gz.tbi" "$task/"
  rm -rf "$R/tmp/$name" "$R/data/$name"
  echo "[deepvariant] $name done in $(( $(date +%s) - t0 ))s -> $task/deepvariant.vcf.gz"
done
