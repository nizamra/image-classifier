#!/bin/bash

# Define variables for easy changes
MODEL="flower_model.h5"
IMAGE="./test_images/orange_dahlia.jpg"
JSON="label_map.json"

echo "-------------------------------------------------------"
echo "STARTING AUTOMATED TESTS FOR PREDICT.PY"
echo "-------------------------------------------------------"

# Test 1: Basic Usage
echo ""
echo "[TEST 1] Basic Usage (Single prediction, no labels)"
python predict.py $IMAGE $MODEL
echo "-------------------------------------------------------"

# Test 2: Top K
echo ""
echo "[TEST 2] Testing --top_k flag (Top 3 classes)"
python predict.py $IMAGE $MODEL --top_k 3
echo "-------------------------------------------------------"

# Test 3: Full Integration
echo ""
echo "[TEST 3] Testing Full Integration (Top 5 + Category Names)"
python predict.py $IMAGE $MODEL --top_k 5 --category_names $JSON
echo "-------------------------------------------------------"

# Test 4: Different Image
echo ""
echo "[TEST 4] Testing with a different flower"
python predict.py ./test_images/wild_pansy.jpg $MODEL --top_k 3 --category_names $JSON
echo "-------------------------------------------------------"

echo "TESTING COMPLETE."