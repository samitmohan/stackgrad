# Reading by week

A 20-week interview plan for ML and computer vision roles, and the file in this repository that belongs to each part of it.
Every file here is short, runs on a laptop CPU, and is written to be understood on the first read.

These files contain full answers. Solve a problem first, then open the file and compare. When the two differ, run the
file's test against your version: it checks against PyTorch, against finite differences, or against the slow obvious way to
compute the same thing.

## Start here

| Read | What it shows |
| --- | --- |
| `stackgrad/micrograd.py` | All of backpropagation on single numbers. Run it with `uv run python -m stackgrad.micrograd` |
| `stackgrad/mlops.py` | The same idea on arrays: every gradient in the framework |
| `stackgrad/tensor.py` | `Tensor`, and `backward()`, which walks the graph |

## Weeks 1 to 4: autograd, training, the classic models

| Week | Topics | Read |
| --- | --- | --- |
| 1 | backpropagation, broadcasting, linear, ridge and logistic regression | `micrograd.py`, `mlops.py` (`unbroadcast`, `Matmul`), `ml/linear.py` |
| 1 | softmax, log-softmax, cross-entropy, BCE from logits | `functional.py`, `loss.py` |
| 2 | lasso, softmax regression, nearest neighbors | `ml/linear.py`, `ml/bayes.py` |
| 3 | naive Bayes, LDA, averaged perceptron | `ml/bayes.py`, `ml/linear.py` |
| 3 | saving a run and resuming it exactly, gradient accumulation | `state.py` (`save_training`), `tests/llm.py` (`test_resume`, `test_accumulated_gradients`) |
| 4 | SVM, decision trees, permutation importance | `ml/linear.py`, `ml/trees.py` |
| 4 | Xavier and Kaiming init, dropout, the norms, Adam, schedules, clipping | `layers.py`, `optim.py` |

## Weeks 5 to 9: vision

| Week | Topics | Read |
| --- | --- | --- |
| 5 | convolution, pooling, ResNet | `conv.py`, `vision/models.py` |
| 5 | RNN, LSTM, GRU | `rnn.py` |
| 5, 6 | bagging, random forest, AdaBoost, gradient boosting, stacking | `ml/trees.py` |
| 6 | transformer, positions, ViT, VAE | `attention.py`, `gpt.py`, `vision/models.py` |
| 7 | resize, blur, Sobel, normalize, letterbox | `vision/image.py` |
| 7 | dilated, depthwise and transposed convolution, receptive field | `conv.py` |
| 7 | k-means, k-means++, DBSCAN | `ml/cluster.py` |
| 8 | IoU, GIoU, CIoU, NMS, soft-NMS | `vision/boxes.py` |
| 8 | anchors, box encoding, matching, RoI align, average precision | `vision/detect.py` |
| 8 | focal, Dice and smooth L1 loss, augmentation | `loss.py`, `vision/image.py` |
| 8 | Hungarian matching, Kalman filter, SORT, ByteTrack, MOTA, IDF1 | `vision/tracker.py` |
| 8 | agglomerative clustering, GMM, PCA | `ml/cluster.py`, `ml/reduce.py` |
| 9 | U-Net, mean IoU, CLIP, distillation | `vision/models.py`, `vision/detect.py`, `loss.py` |
| 9 | a detector from drawing to mAP, with and without NMS | `examples/detector.py` |
| 9 | isolation forest, t-SNE, k-fold | `ml/trees.py`, `ml/reduce.py`, `ml/prepare.py` |

## Weeks 10 to 13: statistics and evaluation

| Week | Topics | Read |
| --- | --- | --- |
| 10 | distributions, Bayes, central limit theorem, maximum likelihood | `ml/stats.py` |
| 10 | p-values, permutation tests, bootstrap, A/B sample size | `ml/stats.py` |
| 11 | ROC-AUC, precision-recall, log loss, calibration, thresholds, slices | `ml/metrics.py` |
| 11 | parameter, FLOP and memory counts | `count.py` |
| 12 | regression metrics, imputation, encoding, scaling, distances | `ml/metrics.py`, `ml/prepare.py`, `ml/bayes.py` |
| 12 | mixture of experts | `moe.py` |
| 12 | all-reduce, data and tensor parallelism, ZeRO | `parallel.py`, `count.py` |
| 13 | leakage, target encoding, time and group splits, point-in-time joins | `ml/prepare.py` |
| 13 | probabilities after downsampling, perplexity | `ml/metrics.py` |

## Weeks 14 to 20: language models, serving, systems

| Week | Topics | Read |
| --- | --- | --- |
| 14 | reward models, DPO, PPO, advantage estimation | `align.py` |
| 14 | GRPO, LoRA | `../train_grpo.py`, `lora.py` |
| 14 | CLIP and SigLIP losses | `loss.py` |
| 15 | KV cache, grouped-query attention, cache size of MHA, GQA, MQA and MLA | `attention.py`, `count.py` |
| 15 | paged cache, prefix caching | `serve/kv_cache.py`, `serve/prefix.py` |
| 16 | int8 and int4, symmetric and asymmetric, per row and per group | `quant.py` |
| 16 | continuous batching, TTFT, TPOT, goodput | `serve/scheduler.py`, `serve/metrics.py` |
| 16 | sampling, beam search, speculative decoding | `sampling.py`, `speculative.py` |
| 17 | chunking, TF-IDF, BM25, fusion, reranking | `text/search.py` |
| 17 | recall@k, MRR, NDCG, BLEU, ROUGE, checking citations | `text/scores.py` |
| 17 | word2vec | `text/word2vec.py` |
| 18 | structured output, tool calls, an MCP server, prompt injection | `structured.py`, `../apps/tools.py`, `../apps/mcp_server.py`, `../apps/agent.py` |
| 19 | drift, input validation, serving skew, shadow deployment, retraining | `ml/monitor.py` |

Paths are relative to `stackgrad/`.

## Things to run

Three programs put the pieces together. All of them run on a CPU.

```sh
uv run python examples/detector.py           # train a detector on drawn shapes
uv run python examples/mnist.py --model vit  # or mlp, cnn, resnet, lstm
uv run python bench/keyword_search.py        # BM25 against TF-IDF on SQuAD
```

**The detector shows what NMS is for.** Its first head lets several cells answer for each object, and its second allows one, as in
YOLOv10. On 300 new images, mAP at IoU 0.5 was 0.995 for the first head with NMS, 0.740 for the same head without it, and
0.942 for the one-answer head, which never needs it.

**MNIST compares five networks on the same 600 steps.** Accuracy on 10,000 held-out digits:

| Model | Weights | Accuracy |
| --- | ---: | ---: |
| ResNet | 19,978 | 0.976 |
| CNN | 9,098 | 0.974 |
| MLP | 101,770 | 0.955 |
| LSTM, reading rows | 24,458 | 0.944 |
| ViT | 105,098 | 0.919 |

The CNN has a tenth of the MLP's weights and beats it, because looking at neighbors first is built into it. The ViT has to learn
that from the data, and 600 steps are few.

**Keyword search beat embeddings at finding the exact paragraph.** On the 200 questions `apps/rag.py` uses, BM25 ranked the right
paragraph first 83% of the time, TF-IDF 66%, and Qwen3-Embedding-0.6B 73%. Within the first three, BM25 (91%) and the embeddings
(91.5%) are level. SQuAD's questions were written by people looking at the paragraph, so they reuse its words, which
favors BM25.

## Checks

```sh
uv run python tests/layers.py   # weeks 1 to 7: losses, convolutions, recurrent layers, mixture of experts
uv run python tests/vision.py   # weeks 5 to 9
uv run python tests/ml.py       # weeks 1 to 13, and monitoring
uv run python tests/llm.py      # weeks 12 to 18
uv run python tests/text.py     # weeks 17 and 18
```

## Not here

Pandas and SQL practice, system design interviews, and anything that needs a cluster or a GPU to mean something. The parallel
training in `parallel.py` is real arithmetic on pretend machines.
