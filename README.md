# zh-en-translator v5 —— 自研 GDE 架构（Grounded Dual-Engine 词库接地双引擎）中英翻译器

开箱即用的中英双向翻译器：纯文本权重 + 纯 Python 推理，**解压即用，无需任何手动配置或权重合并**。

## 一、文件清单（8 个文件，必须放在同一目录）

| # | 文件 | 说明 | 大小（约） |
|---|------|------|-----------|
| 1 | `weights_v5.json` | 神经先验权重（自研训练，纯文本 base64 fp16，101 个张量，词表 7000 / d_model 192） | 9.0 MB |
| 2 | `config_v5.json` | 架构与运行配置（层数、beam、精编覆盖层词表等） | 24 KB |
| 3 | `tokenizer_v5.json` | 自研 BPE 分词器（3072 基元 + 合并规则） | 51 KB |
| 4 | `lexicon_zh_v5.json` | 中→英大词库（CC-CEDICT 清洗，60,494 条） | 3.4 MB |
| 5 | `lexicon_en_v5.json` | 英→中大词库（CC-CEDICT 清洗，39,377 条） | 1.7 MB |
| 6 | `tm_v5.json` | 翻译记忆（高频场景金句快路） | 56 KB |
| 7 | `infer_v5.py` | 推理脚本（入口） | 76 KB |
| 8 | `README_v5.md` | 本说明文档 | — |

全套总大小约 **14.3 MB**，权重为**纯文本格式**（JSON + base64 编码的 fp16 张量），无需 LFS。

## 二、运行环境依赖

- Python 3.8+
- numpy（唯一第三方依赖：`pip install numpy`）
- 无需 torch / transformers / GPU

## 三、运行命令

```bash
# 自动识别方向（推荐：含中文自动中→英，纯英文自动英→中）
python3 infer_v5.py --text "谢谢你的帮助"
python3 infer_v5.py --text "How are you?"

# 强制指定方向
python3 infer_v5.py --dir zh2en --text "我有点不高兴"
python3 infer_v5.py --dir en2zh --text "I am a bit unhappy."

# 查看命中引擎路径与单句耗时（输出到 stderr）
python3 infer_v5.py --text "你好" --detail

# 批量翻译（每行一句）
echo -e "你好\n今天天气怎么样？" | python3 infer_v5.py --stdin
```

## 四、架构要点

- **引擎 A（组合式）**：TM 快路 → 句式模式库 → 词库组合式 + 语法修正（主语系动词补全、冠词、语序）。
- **引擎 B（神经先验）**：Transformer encoder-decoder（post-LN、正弦位置编码、权重绑定），beam-4 + 词库引导偏置解码。
- **乱码硬门控**：n-gram 流畅度、复读检测、非词典词占比统一把关，门控不过自动回退组合式结果，保证零乱码。
- **词库分级**：代码内精编核心层 > config 精编覆盖层 > CC-CEDict 大词库（长尾兜底）。

## 五、性能参考（实测）

- 冷启动（含加载 9MB 权重）：单句约 0.8–1.5 秒
- 热态单句推理：约 0.5–15 毫秒（组合式管线）
- 适合日常场景短句；复杂长句由神经先验 + 门控兜底，未登录词原样保留（可读、不乱码）。

## 六、常见问题

- **Q: 换目录运行会失效吗？** 不会。脚本按自身所在目录（`__file__`）加载全部资源，把 8 个文件一起移动即可。
- **Q: 需要合并/转换权重吗？** 不需要。`weights_v5.json` 加载时自动完成 fp16→fp32 还原与 qkv 拼接。
- **Q: 输出带生僻英文词正常吗？** 未登录词按原样保留属预期行为（保证可读性）。

## 七、模型规格

- 参数量：**3,372,736**（3.37M），101 个张量，权重绑定（embedding 与输出层共享）
- 结构：d_model 192 / n_heads 4 / d_ff 512 / encoder 3 层 / decoder 2 层 / 词表 7000 / max_len 50
- 特殊符号：`<pad>=0, <s>=1, </s>=2, <unk>=3, <2en>=4, <2zh>=5`
- 训练：自训 v4.1 权重续训（CPU），TM 金标对 ×5 + 日常种子对 ×8 + CC-CEDICT 词对双向 + 每 epoch 30k News-Commentary 句对
- 方向判定：CJK 字符占比 ≥ 0.2 判为中文 → 中译英，否则英译中

## 八、许可证与致谢

- **本仓库代码（`infer_v5.py`）**：MIT License，见 [LICENSE](LICENSE)。
- **词库数据 `lexicon_zh_v5.json` / `lexicon_en_v5.json`**：清洗自 **CC-CEDICT**，遵循 **CC BY-SA 4.0** 许可分发。
  - 原始项目：<https://www.mdbg.net/chinese/dictionary?page=cc-cedict>
  - 许可全文：<https://creativecommons.org/licenses/by-sa/4.0/>
  - 引用时请保留上述署名，衍生词库需以相同许可（CC BY-SA 4.0）共享。
- **翻译记忆 `tm_v5.json` 与神经权重 `weights_v5.json`**：本项目自建/自训。
- 训练语料含 News-Commentary 句对，仅用于研究用途，请遵守原始语料的使用条款。

## 九、已知限制

- 模型规模仅 3.37M 参数，面向**日常短句**；长句、专业术语、文学性文本的译文会有语法生硬或语序不自然的情况。
- 未登录词（词库与词表都没有的词）会原样保留，不做音译或意译猜测。
- 不下架、不保证生产级质量；正式商用场景建议接入更大规模模型。
