#!/usr/bin/env bash
# Reproduces every result in the report. Usage: bash run_all.sh
# Extra options are passed on to every run, e.g. a quick test:
#   bash run_all.sh --subset 2000 --max-epochs 2
cd "$(dirname "$0")"

# Model 1: HMM trained with EM (6 runs side by side, one CPU thread each)
export OMP_NUM_THREADS=1
for tag in upos xpos; do
  for method in EM hardEM sEM; do
    uv run python main.py train-test hmm-$method $tag --max-epochs 6 5 \
        --experiment-name hmm-${method}_$tag "$@" &
  done
done
wait

# Supervised upper bound (trained on the true tags)
for tag in upos xpos; do
  uv run python main.py train-test hmm-mle $tag --experiment-name hmm-mle_$tag "$@"
done

# Model 2: neural HMM
export OMP_NUM_THREADS=6
for tag in upos xpos; do
  uv run python main.py train-test nhmm $tag --max-epochs 6 5 \
      --experiment-name nhmm_$tag "$@" &
done
wait

# Model 4: K-means over BERT (BERT runs once; XPOS reuses its embeddings)
export OMP_NUM_THREADS=8
uv run python main.py train-test kmeans upos --max-epochs 30 \
    --experiment-name kmeans_upos "$@"
embeddings=$(ls -d logs/kmeans_upos_*/word_embedding.pkl | tail -1)
uv run python main.py train-test kmeans xpos --max-epochs 30 \
    --experiment-name kmeans_xpos --word-embedding-path "$embeddings" "$@"