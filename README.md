# ErrorLens Agent

预测值偏差最大的是哪些样本？它们的原始记录有什么共同点？ErrorLens 把这两个问题放在同一次分析里：上传 CSV，用中文说明想查什么，再从误差排名点回原始行。项目沿用了 [ErrorLens 原型](https://github.com/yipeizhen927-rgb/errorlens)的异常发现与样本核查设计。

[产品设计思考](PRODUCT_DESIGN.md)

## 从聊天到报告

![ErrorLens 的聊天界面，底部可以上传 CSV 并输入分析需求](docs/images/chat.png)

1. **上传与检查。** 上传 [光伏演示 CSV](demo/simulated_pv.csv)，发送「分析这份数据」。后端检查表头、样本编号和数值，发现问题时提示修正位置。
2. **第一次人工确认：选择分析方向。** 需求较宽泛时，Agent 根据字段和样本数给出多选项。可以同时勾选排名、原始行回查和组间比较，也可以补充文字。如果已经给出了明确的样本范围和任务，Agent 会直接开始取证。
3. **工具分析。** Python 工具按绝对误差排名，用同一批样本编号回查记录，并在需要时计算入选组与其余组的特征均值。误差采用「预测值减实际值」，正值为高估。
4. **第二次人工确认：选择报告栏目。** Agent 说明做了哪些分析以及推荐理由。调整栏目、填写补充要求并确认后，聊天窗口先给出文字结论。两个暂停点都使用 LangGraph 检查点，可刷新页面或从历史会话继续。
5. **按需生成 HTML。** 点击「生成数据报告」才会生成文件。排名行支持悬停预览和整行点击；详情页可切换对照样本，点击蓝色样本编号会在原始 CSV 表格中高亮对应行。

![光伏演示数据的预测误差排名和悬停卡片](docs/images/ranking.png)

![样本详情中的 CSV 原始行定位](docs/images/source.png)

想先看结果，可以下载[实际生成的光伏分析报告](demo/光伏误差分析报告.html)，用浏览器打开。样式、交互和原始数据已嵌入文件，断网后仍可核查。

## 安装与运行

后端使用 Python 3.12、FastAPI、LangGraph 和 SQLite；模型使用 DeepSeek。聊天页面使用 React、Vite 和 Tailwind CSS。仓库附带构建后的前端，本地运行只需 Python 和 [uv](https://docs.astral.sh/uv/)。

在 macOS 或 Linux 终端执行：

```sh
git clone https://github.com/yipeizhen927-rgb/ErrorLens-Agent.git
cd ErrorLens-Agent
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
cp .env.example .env
```

在本地 `.env` 中填写 `DEEPSEEK_API_KEY`，按账号可用模型设置 `DEEPSEEK_MODEL`，然后启动：

```sh
./run.sh
```

打开 [本地聊天页面](http://127.0.0.1:8032/)。需要更换端口时可运行 `PORT=8033 ./run.sh`。修改前端源码后，在 `frontend/` 执行 `npm ci && npm run build` 重新构建。

## 测试与适用范围

- 发布前运行 `.venv/bin/python -m unittest discover`，87 项测试全部通过，覆盖数据预检、工具参数、证据引用、暂停恢复、会话隔离和报告生成。真实 DeepSeek 已分别验证 Top 3、Top 5、Top 10 的完整流程。
- Chrome 已验证下载后的 HTML 能离线操作，包括排名行的悬停和跳转、切换样本以及原始行高亮。移动端验证使用 Chrome 触屏模拟。
- 支持最大 5 MiB 的 UTF-8 CSV。默认列为 `sample_id`、`actual` 和 `predicted`；其他列名与单位可在[数据集配置](data/datasets.json)中按文件名映射。演示数据为模拟光伏记录。
- Agent 分析需要联网调用模型。原因假设仅用于指导核查，组间差异不能证明因果。报告内嵌上传数据的完整快照，分享 HTML 也会分享这些原始记录。
