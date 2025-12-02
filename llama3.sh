#!/usr/bin/env bash

python3 run_cross_layer.py \
  --model /cephfs/shared/impact/LLM_models/llama3/Meta-Llama-3-8B-hf \
  --dataset wikitext2 \
  --low_quant_method arb-rc \
  --blocksize 4 \
  --salient_metric hessian \
  --device "cuda:0" \
  --save /cephfs/shared/yangning/yn/cross_bi/saved \
  --num_p 1 \
  --order2_group \
  --eval \
  --quantize-us \
  --us-bits 4 \
  > /cephfs/shared/yangning/yn/cross_bi/result/llama3_8b_4bit.log 2>&1