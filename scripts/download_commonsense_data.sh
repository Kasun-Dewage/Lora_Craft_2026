#!/bin/bash
# Download the Commonsense-170K training corpus and the eight evaluation sets
# from the LLM-Adapters repository into ./data/
set -e

DATA_ROOT=${1:-./data}
mkdir -p "${DATA_ROOT}"

TMP=$(mktemp -d)
echo "Cloning LLM-Adapters (shallow) into ${TMP}..."
git clone --depth 1 https://github.com/AGI-Edgerunners/LLM-Adapters.git "${TMP}/LLM-Adapters"

echo "Copying training set and evaluation datasets..."
mkdir -p "${DATA_ROOT}/ft-training_set"
cp "${TMP}/LLM-Adapters/ft-training_set/commonsense_170k.json" "${DATA_ROOT}/ft-training_set/"
cp -r "${TMP}/LLM-Adapters/dataset" "${DATA_ROOT}/"

rm -rf "${TMP}"

echo "Done. Layout:"
echo "  ${DATA_ROOT}/ft-training_set/commonsense_170k.json"
echo "  ${DATA_ROOT}/dataset/{boolq,piqa,social_i_qa,hellaswag,winogrande,ARC-Challenge,ARC-Easy,openbookqa}"
