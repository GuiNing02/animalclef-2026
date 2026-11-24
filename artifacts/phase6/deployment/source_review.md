# Phase 6 来源、许可与训练数据审查

## 公开参考

- DS@GT 以各物种预处理和全局检索生成候选，对图对用 LightGlue 与 LightGBM 打分，再用局部证据和邻域规则限制桥接，最终进行 Leiden。赛时 Private ARI 0.67424。其第五名配置给海龟使用 MegaDescriptor 384，其他分支依赖 MiewID。公开仓库根目录未见许可文件，因此只借鉴方法，未移植源码。 [论文](https://arxiv.org/html/2607.16453v1) · [核对的源码版本](https://github.com/dsgt-arc/animalclef-2026/tree/16c939a83a1b5a9d7bc3d560715ffff3c50590bc)
- Gilles Colling 的第六名方案使用物种专用 MegaDescriptor 微调及图库锚定，并对蝾螈和角蜥用 XGBoost 作为配对门。其源码按图像留出评估，本项目进一步按 identity 和重复组件隔离。其代码为 MIT，已发布权重仍受上游数据和骨干限制，本项目未下载或使用。 [作者说明](https://gillescolling.com/side-projects/animal-clef-2026/) · [配对分类代码](https://github.com/gcol33/animal-clef-2026/blob/1a572e3be235f50c802c5f9e04e7ebf6c1b48a28/scripts/train_pair_classifier.py)
- M.I.A. 对分割图像计算经校准的全局与局部相似度，用 Query–Query 图分簇，另以 Query–Gallery 分数做已知身份赋值。Apache-2.0 覆盖公开代码，分割数据、MiewID 骨干和派生权重具有独立依据，本项目继续禁用 MiewID。该方案为未来把聚类和图库锚定分开提供参考。 [论文](https://arxiv.org/html/2608.02469v1) · [核对的源码版本](https://github.com/MIA-AI-Team/AnimalCLEF26/tree/cd3d015374a6544c92e6bbf8d8c277dccc8d99ea)
- 本轮使用项目已有的 Kaggle 官方有标签训练照片、DINOv2 和 ALIKED/DISK 匹配缓存。未使用其他参赛者的提交、权重、预测、缓存、标注或隐藏测试标签。官方页面将 MegaDescriptor 列为提供的模型。 [官方说明](https://www.imageclef.org/AnimalCLEF2026) · [主办方赛后协议](https://ceur-ws.org/Vol-4283/paper316.pdf)

## 两个 BVRA checkpoint

| 型号 | Revision | SHA-256 | 权重许可 |
|---|---|---|---|
| MegaDescriptor-T-224 | `3ea58ff6c6195bc748bb86c111ff40c32bdddcba` | `62f53e6335d5f8ea4d764c91b442f8daa5ce7f316d388cc890e06c943218190c` | CC BY-NC 4.0 |
| MegaDescriptor-L-384 | `33b3c6f4ee0c386a4126cc3dcd23843920613fa1` | `ccfe757f50f7984a115ffe00921cd4c09e260e645215463b23814586040227a3` | CC BY-NC 4.0 |

以发布者模型卡的 CC BY-NC 4.0 作为权重使用范围。原始 `config.json` 的 `pretrained_cfg.license` 字段写 MIT，不能据此将训练权重当作 MIT 发布。本项目为非商业课程使用，权重及缓存留在本地。两仓库的固定 revision 各有一个 PyTorch ZIP 权重，未提供 safetensors。核对文件大小、SHA-256 和 ZIP 容器后，通过本地已安装的 timm Swin、PyTorch `weights_only=True` 和严格参数匹配载入。PyTorch state 仅取模型张量，checkpoint 中的训练目标元数据不参与推理。 [T-224 模型卡](https://huggingface.co/BVRA/MegaDescriptor-T-224/tree/3ea58ff6c6195bc748bb86c111ff40c32bdddcba) · [L-384 模型卡](https://huggingface.co/BVRA/MegaDescriptor-L-384/tree/33b3c6f4ee0c386a4126cc3dcd23843920613fa1) · [权重许可](https://creativecommons.org/licenses/by-nc/4.0/)

## 预训练重叠

MegaDescriptor 论文说明其训练集包含 SeaTurtleIDHeads，并说明该数据与 SeaTurtleID2022 高度重叠。原作者在后续工作的海龟实验中也明确指出，在相同数据来源上评估 MegaDescriptor 存在训练个体重叠解释。因此本轮海龟结果从首轮开始即标为预训练重叠风险，不能作为无重叠泛化的证据。两 checkpoint 未发布可逐图核查的完整训练清单，无法从公开证据确证 AnimalCLEF 官方 500 张海龟测试照片逐张是否重叠。猞猁、蝾螈及角蜥也没有完成逐图排除，不能宣称已证实无重叠。本轮没有对官方测试图做推理。 [MegaDescriptor 原始论文与训练说明](https://qmro.qmul.ac.uk/xmlui/bitstream/handle/123456789/92042/Papafitsoros%20WildlifeDatasets%3A%20An%20open-source%20toolkit%20for%20animal%20re-identification%202023%20Accepted.pdf?isAllowed=y&sequence=2) · [作者海龟研究](https://www.sciencedirect.com/science/article/pii/S1574954125001670) · [训练流程](https://wildlifedatasets.github.io/wildlife-tools/megadescriptor/)
